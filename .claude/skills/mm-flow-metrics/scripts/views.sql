-- Backlog Steward — derived flow-metric views over the append-only flow_event log.
--
-- NO AGENT CLOCK: every duration is computed here, at query time, from the
-- immutable timestamps in flow_event. Interval SQL per research/metrics-data-layer.md.
--
-- `steward_now()` is the reference "now" for open intervals / aging. It defaults
-- to the wall clock; tests (and what-if queries) override it with
-- `CREATE OR REPLACE MACRO steward_now() AS TIMESTAMP '...'` for determinism.
--
-- "First active-work state" for cycle time is 'In Progress' (design §13 constraint 4 /
-- research open-q 3). This belongs in .claude/steward.yml; hardcoded here as the v1
-- default until the config is wired (Phase 0.2). Change in ONE place: cycle_time below.

-- steward_now() is the reference "now" for open intervals / aging. It must be
-- one consistent UTC basis: event_ts is stored naive-UTC, so `now() AT TIME
-- ZONE 'UTC'` (not CAST(now() AS TIMESTAMP), which drops tz to LOCAL wall time)
-- keeps ages non-negative on a non-UTC host (M1).
CREATE OR REPLACE MACRO steward_now() AS now() AT TIME ZONE 'UTC';

-- Status intervals: collapse ADJACENT observations of an unchanged state into
-- one interval (B1 — a re-stamped same state must not reset aging), breaking
-- event_ts ties by the monotonic ingest_seq so equal-timestamp facts keep
-- source order (M2). Each interval lasts until the next DISTINCT state for the
-- item, or steward_now() if open.
CREATE OR REPLACE VIEW status_interval AS
WITH ev AS (
    SELECT
        item_node_id, card_id, to_state AS state, event_ts, ingest_seq,
        LAG(to_state) OVER w AS prev_state
    FROM flow_event
    WHERE kind = 'status'
    WINDOW w AS (PARTITION BY item_node_id ORDER BY event_ts, ingest_seq)
),
grp AS (
    SELECT
        item_node_id, card_id, state, event_ts, ingest_seq,
        SUM(CASE WHEN prev_state IS NULL OR state IS DISTINCT FROM prev_state
                 THEN 1 ELSE 0 END)
            OVER (PARTITION BY item_node_id ORDER BY event_ts, ingest_seq) AS g
    FROM ev
),
collapsed AS (
    SELECT
        item_node_id,
        ANY_VALUE(card_id) AS card_id,
        ANY_VALUE(state) AS state,
        MIN(event_ts) AS state_start,
        MIN(ingest_seq) AS grp_seq
    FROM grp
    GROUP BY item_node_id, g
)
SELECT
    item_node_id,
    card_id,
    state,
    state_start,
    LEAD(state_start) OVER win AS state_end,
    LEAD(state_start) OVER win IS NULL AS is_current
FROM collapsed
WINDOW win AS (PARTITION BY item_node_id ORDER BY state_start, grp_seq);

-- Raw pause intervals: pair each 'added' of blocked/needs-info with the NEXT
-- event for that (item,label); if none follows, the pause runs to steward_now().
CREATE OR REPLACE VIEW blocked_interval AS
WITH lbl AS (
    SELECT
        item_node_id,
        label,
        label_action,
        event_ts,
        LEAD(event_ts) OVER (
            PARTITION BY item_node_id, label ORDER BY event_ts, ingest_seq
        ) AS next_ts
    FROM flow_event
    WHERE kind = 'label' AND label IN ('blocked', 'needs-info')
)
SELECT
    item_node_id,
    event_ts AS blk_start,
    COALESCE(next_ts, steward_now()) AS blk_end
FROM lbl
WHERE label_action = 'added';

-- Merge overlapping/adjacent pause intervals per item into disjoint intervals
-- (gaps-and-islands) so blocked+needs-info overlap is a union, not double-counted.
CREATE OR REPLACE VIEW blocked_merged AS
WITH ordered AS (
    SELECT
        item_node_id,
        blk_start AS s,
        blk_end AS e,
        MAX(blk_end) OVER (
            PARTITION BY item_node_id ORDER BY blk_start
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prev_max_e
    FROM blocked_interval
),
grp AS (
    SELECT
        item_node_id, s, e,
        SUM(CASE WHEN prev_max_e IS NULL OR s > prev_max_e THEN 1 ELSE 0 END)
            OVER (PARTITION BY item_node_id ORDER BY s) AS g
    FROM ordered
)
SELECT item_node_id, MIN(s) AS blk_start, MAX(e) AS blk_end
FROM grp
GROUP BY item_node_id, g;

-- Seconds of pause overlapping an arbitrary [lo, hi) window for one item.
CREATE OR REPLACE MACRO blocked_overlap_secs(p_item, p_lo, p_hi) AS (
    SELECT COALESCE(SUM(
        GREATEST(0, EXTRACT(EPOCH FROM (
            LEAST(p_hi, b.blk_end) - GREATEST(p_lo, b.blk_start)
        )))
    ), 0)
    FROM blocked_merged b
    WHERE b.item_node_id = p_item
);

-- Time in state, gross and NET (minus the union of overlapping pause intervals).
CREATE OR REPLACE VIEW time_in_state AS
SELECT
    si.item_node_id,
    si.card_id,
    si.state,
    si.state_start,
    COALESCE(si.state_end, steward_now()) AS state_end,
    si.is_current,
    EXTRACT(EPOCH FROM (COALESCE(si.state_end, steward_now()) - si.state_start)) AS gross_secs,
    EXTRACT(EPOCH FROM (COALESCE(si.state_end, steward_now()) - si.state_start))
        - blocked_overlap_secs(si.item_node_id, si.state_start, COALESCE(si.state_end, steward_now()))
        AS net_secs
FROM status_interval si;

-- Aging WIP: the active seconds accrued in the CURRENT (still-open) state.
-- Terminal states (Done + a verified departure) are not stall candidates (M6).
CREATE OR REPLACE VIEW aging_wip AS
SELECT item_node_id, card_id, state, state_start, gross_secs, net_secs
FROM time_in_state
WHERE is_current AND state NOT IN ('Done', '(cleared)');

-- Cycle time: first entry into the active-work state -> the first Done that
-- FOLLOWS that start, minus pauses. Pairing the completion to its preceding
-- start keeps the interval non-negative even if a stray earlier Done was
-- observed out of order or the card was reopened (M5).
CREATE OR REPLACE VIEW cycle_time AS
WITH active_start AS (
    SELECT item_node_id, MIN(event_ts) AS t0
    FROM flow_event
    WHERE kind = 'status' AND to_state = 'In Progress'  -- config: steward.yml active state
    GROUP BY item_node_id
),
done AS (
    SELECT a.item_node_id, MIN(f.event_ts) AS t1
    FROM active_start a
    JOIN flow_event f
        ON f.item_node_id = a.item_node_id
       AND f.kind = 'status' AND f.to_state = 'Done'
       AND f.event_ts >= a.t0
    GROUP BY a.item_node_id
)
SELECT
    a.item_node_id,
    a.t0,
    d.t1,
    EXTRACT(EPOCH FROM (d.t1 - a.t0)) AS gross_secs,
    EXTRACT(EPOCH FROM (d.t1 - a.t0)) - blocked_overlap_secs(a.item_node_id, a.t0, d.t1) AS net_secs
FROM active_start a
JOIN done d USING (item_node_id);

-- Lead time: created -> first Done (calendar, no pause subtraction).
CREATE OR REPLACE VIEW lead_time AS
WITH created AS (
    SELECT item_node_id, MIN(event_ts) AS t0
    FROM flow_event WHERE kind = 'created' GROUP BY item_node_id
),
done AS (
    SELECT item_node_id, MIN(event_ts) AS t1
    FROM flow_event WHERE kind = 'status' AND to_state = 'Done' GROUP BY item_node_id
)
SELECT c.item_node_id, c.t0, d.t1, EXTRACT(EPOCH FROM (d.t1 - c.t0)) AS lead_secs
FROM created c
JOIN done d USING (item_node_id);

-- Throughput: count of DISTINCT items whose FIRST completion fell in each ISO
-- week. Counting the completion transition (not every Done fact) means a
-- re-observed Done cannot inflate the count (M4).
CREATE OR REPLACE VIEW throughput AS
WITH done AS (
    SELECT item_node_id, MIN(event_ts) AS done_ts
    FROM flow_event
    WHERE kind = 'status' AND to_state = 'Done'
    GROUP BY item_node_id
)
SELECT date_trunc('week', done_ts) AS week, COUNT(*) AS done_count
FROM done
GROUP BY 1
ORDER BY 1;

-- Cumulative flow: each item sampled ONCE per day, at the end-of-day cutoff, in
-- whichever state it occupies then (M3 — not every interval touching the day,
-- which double-counts a same-day move and any re-observation). An open interval
-- (state_end IS NULL) counts for every day at/after its start.
CREATE OR REPLACE VIEW cfd AS
WITH spine AS (
    SELECT CAST(d AS DATE) AS day
    FROM range(
        (SELECT date_trunc('day', MIN(event_ts)) FROM flow_event),
        (SELECT date_trunc('day', steward_now())) + INTERVAL 1 DAY,
        INTERVAL 1 DAY
    ) t(d)
),
sampled AS (
    SELECT sp.day, si.item_node_id, si.state
    FROM spine sp
    JOIN status_interval si
        ON si.state_start <= sp.day + INTERVAL 1 DAY
       AND (si.state_end IS NULL OR si.state_end > sp.day + INTERVAL 1 DAY)
)
SELECT day, state, COUNT(DISTINCT item_node_id) AS cards
FROM sampled
GROUP BY day, state
ORDER BY day, state;
