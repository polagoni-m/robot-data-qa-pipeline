-- ID switch / fragmentation: a track starts right after another track of the same class ended, where
-- that track was predicted to be (constant velocity from its last two rows).
WITH s AS (
    SELECT drive, track_id, frame, t, cls, xw, yw,
           ROW_NUMBER() OVER (PARTITION BY drive, track_id ORDER BY frame)      AS rn_first,
           ROW_NUMBER() OVER (PARTITION BY drive, track_id ORDER BY frame DESC) AS rn_last,
           (xw - LAG(xw) OVER trk) / NULLIF(t - LAG(t) OVER trk, 0) AS vx,
           (yw - LAG(yw) OVER trk) / NULLIF(t - LAG(t) OVER trk, 0) AS vy
    FROM av_labels WHERE label_set = %(label_set)s
    WINDOW trk AS (PARTITION BY drive, track_id ORDER BY frame)
), starts AS (SELECT * FROM s WHERE rn_first = 1),
   ends   AS (SELECT * FROM s WHERE rn_last = 1),
   pairs  AS (
    SELECT st.drive, st.track_id, st.frame, en.track_id AS prev_track, st.frame - en.frame AS dframe,
           sqrt(power(st.xw - (en.xw + COALESCE(en.vx, 0) * (st.t - en.t)), 2)
              + power(st.yw - (en.yw + COALESCE(en.vy, 0) * (st.t - en.t)), 2)) AS miss_m
    FROM starts st
    JOIN ends en ON en.drive = st.drive AND en.track_id <> st.track_id AND en.cls = st.cls
                AND st.frame - en.frame BETWEEN 1 AND %(switch_max_gap)s
)
SELECT DISTINCT ON (drive, track_id, frame) drive, track_id, frame,
       concat('starts ', dframe, ' frame(s) after track ', prev_track, ' ended, ',
              round(miss_m::numeric, 2), ' m from its predicted position') AS detail
FROM pairs
WHERE miss_m < %(switch_dist_m)s
ORDER BY drive, track_id, frame, miss_m;
