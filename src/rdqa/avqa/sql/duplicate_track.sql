-- Duplicate object: two tracks have box centres (BEV) closer than max(min_m, frac * narrower width)
-- in the same frame, i.e. two boxes on one object. The row of the shorter track is flagged
-- (ties: the higher track id). People walking side by side are ~0.5-0.8 m apart and stay below it.
WITH a AS (
    SELECT drive, track_id, frame, cls, xw, yw, w,
           COUNT(*) OVER (PARTITION BY drive, track_id) AS n_trk
    FROM av_labels WHERE label_set = %(label_set)s
)
SELECT DISTINCT ON (a.drive, a.track_id, a.frame) a.drive, a.track_id, a.frame,
       concat(a.cls, ' overlaps track ', b.track_id, ' (', b.cls, ') at ',
              round(sqrt(power(a.xw - b.xw, 2) + power(a.yw - b.yw, 2))::numeric, 2), ' m') AS detail
FROM a JOIN a b ON b.drive = a.drive AND b.frame = a.frame AND b.track_id <> a.track_id
WHERE sqrt(power(a.xw - b.xw, 2) + power(a.yw - b.yw, 2))
        < GREATEST(%(dup_min_m)s, %(dup_frac)s * LEAST(a.w, b.w))
  AND (a.n_trk < b.n_trk OR (a.n_trk = b.n_trk AND a.track_id > b.track_id))
ORDER BY a.drive, a.track_id, a.frame;
