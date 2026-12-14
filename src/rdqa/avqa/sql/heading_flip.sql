-- Heading flip: yaw changes by more than the threshold from the previous AND to the next row
-- (an isolated ~180 deg flip), or from the previous row on the last row of a track.
WITH w AS (
    SELECT drive, track_id, frame,
           abs(atan2(sin(yaww - LAG(yaww) OVER trk), cos(yaww - LAG(yaww) OVER trk)))  AS d_in,
           abs(atan2(sin(LEAD(yaww) OVER trk - yaww), cos(LEAD(yaww) OVER trk - yaww))) AS d_out
    FROM av_labels WHERE label_set = %(label_set)s
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
)
SELECT drive, track_id, frame,
       concat('heading change in ', round(degrees(d_in)::numeric, 1), ' deg, out ',
              round(degrees(d_out)::numeric, 1), ' deg') AS detail
FROM w
WHERE (d_in > %(heading_thr_rad)s AND (d_out > %(heading_thr_rad)s OR d_out IS NULL))
   OR (d_in IS NULL AND d_out > %(heading_thr_rad)s);
