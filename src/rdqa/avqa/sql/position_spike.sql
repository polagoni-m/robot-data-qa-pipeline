-- Position spike: a row lies far from the position linearly interpolated (in time) between its
-- previous and next row, and further than both neighbours do (the neighbours of a displaced row
-- deviate by about half as much, so only the local maximum is flagged). Second-difference test;
-- catches jumps too small for the speed rule.
WITH w AS (
    SELECT drive, track_id, frame, cls, xw, yw, t,
           LAG(xw) OVER trk AS px, LAG(yw) OVER trk AS py, LAG(t) OVER trk AS pt,
           LEAD(xw) OVER trk AS nx, LEAD(yw) OVER trk AS ny, LEAD(t) OVER trk AS nt
    FROM av_labels WHERE label_set = %(label_set)s
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
), d AS (
    SELECT *, CASE WHEN px IS NOT NULL AND nx IS NOT NULL AND nt > pt THEN
                   sqrt(power(xw - (px + (nx - px) * (t - pt) / (nt - pt)), 2)
                      + power(yw - (py + (ny - py) * (t - pt) / (nt - pt)), 2)) END AS dev
    FROM w
), m AS (
    SELECT *, LAG(dev) OVER trk AS dev_prev, LEAD(dev) OVER trk AS dev_next
    FROM d
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
)
SELECT m.drive, m.track_id, m.frame,
       concat(round(dev::numeric, 2), ' m from the interpolated position (limit ', c.spike_m, ' m)') AS detail
FROM m JOIN qa_class_limits c ON c.cls = m.cls
WHERE m.dev > c.spike_m
  AND m.dev > COALESCE(m.dev_prev, 0) AND m.dev > COALESCE(m.dev_next, 0);
