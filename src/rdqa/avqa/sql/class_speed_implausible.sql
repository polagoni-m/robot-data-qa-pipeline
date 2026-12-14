-- Class / motion mismatch (track level): the median speed of a track is above its class maximum,
-- e.g. a "Pedestrian" moving at car speed. One row per track (its first frame). Not scored with
-- injected errors; reported on the clean labels.
WITH v AS (
    SELECT drive, track_id, frame, cls,
           sqrt(power(xw - LAG(xw) OVER trk, 2) + power(yw - LAG(yw) OVER trk, 2))
               / NULLIF(t - LAG(t) OVER trk, 0) AS speed,
           FIRST_VALUE(frame) OVER trk AS first_frame
    FROM av_labels WHERE label_set = %(label_set)s
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
), trk AS (
    SELECT drive, track_id, MIN(first_frame) AS frame, MODE() WITHIN GROUP (ORDER BY cls) AS cls,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY speed) AS med_speed, COUNT(*) AS n
    FROM v GROUP BY drive, track_id
)
SELECT trk.drive, trk.track_id, trk.frame,
       concat(trk.cls, ' track of ', n, ' frames, median speed ', round(med_speed::numeric, 1),
              ' m/s > limit ', c.vmax_mps) AS detail
FROM trk JOIN qa_class_limits c ON c.cls = trk.cls
WHERE trk.med_speed > c.vmax_mps;
