-- Class flicker: a row whose class is a minority class within its track (the track "flickers").
WITH w AS (
    SELECT drive, track_id, frame, cls,
           LAG(cls)  OVER trk AS prev_cls,
           LEAD(cls) OVER trk AS next_cls,
           COUNT(*) OVER (PARTITION BY drive, track_id, cls) AS n_cls,
           COUNT(*) OVER (PARTITION BY drive, track_id)      AS n_trk
    FROM av_labels
    WHERE label_set = %(label_set)s
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
)
SELECT drive, track_id, frame,
       concat(cls, ' in ', n_trk, '-frame track; this class on ', n_cls, ' frame(s); prev=', prev_cls,
              ' next=', next_cls) AS detail
FROM w
WHERE 2 * n_cls < n_trk;
