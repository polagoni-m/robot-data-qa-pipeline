-- Track gap: a track skips one or more frames (object labelled, then missing, then labelled again).
WITH w AS (
    SELECT drive, track_id, frame,
           frame - LAG(frame) OVER (PARTITION BY drive, track_id ORDER BY frame) AS step
    FROM av_labels WHERE label_set = %(label_set)s
)
SELECT drive, track_id, frame, concat('missing ', step - 1, ' frame(s) before this one') AS detail
FROM w
WHERE step > 1;
