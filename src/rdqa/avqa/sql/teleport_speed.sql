-- Teleport (speed): the implied world-frame speed into AND out of a row exceed the class maximum,
-- while skipping the row (previous -> next) would be plausible: a single displaced row, not a track that
-- is fast all along (that is class_speed_implausible). First/last rows of a track: the one step
-- touching them is too fast but the next/previous step is not.
WITH v AS (
    SELECT drive, track_id, frame, cls, xw, yw, t,
           sqrt(power(xw - LAG(xw) OVER trk, 2) + power(yw - LAG(yw) OVER trk, 2))
               / NULLIF(t - LAG(t) OVER trk, 0) AS v_in,
           sqrt(power(LEAD(xw) OVER trk - LAG(xw) OVER trk, 2) + power(LEAD(yw) OVER trk - LAG(yw) OVER trk, 2))
               / NULLIF(LEAD(t) OVER trk - LAG(t) OVER trk, 0) AS v_skip
    FROM av_labels WHERE label_set = %(label_set)s
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
), w AS (
    SELECT *, LEAD(v_in) OVER trk AS v_out, LEAD(v_in, 2) OVER trk AS v_out_next, LAG(v_in) OVER trk AS v_in_prev
    FROM v
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
)
SELECT w.drive, w.track_id, w.frame,
       concat('speed in ', COALESCE(round(v_in::numeric, 1)::text, '-'), ' m/s, out ',
              COALESCE(round(v_out::numeric, 1)::text, '-'), ' m/s, skipping this row ',
              COALESCE(round(v_skip::numeric, 1)::text, '-'), ' m/s, limit ', c.vmax_mps) AS detail
FROM w JOIN qa_class_limits c ON c.cls = w.cls
WHERE (v_in > c.vmax_mps AND v_out > c.vmax_mps AND v_skip <= c.vmax_mps)
   OR (v_in IS NULL AND v_out > c.vmax_mps AND v_out_next <= c.vmax_mps)    -- first row of a track
   OR (v_out IS NULL AND v_in > c.vmax_mps AND v_in_prev <= c.vmax_mps);    -- last row of a track
