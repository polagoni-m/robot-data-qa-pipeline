-- Box-size drift: l, w or h deviates from the track median by more than the class tolerance.
-- (A labelled object keeps one physical size; KITTI tracklets store one size per track.)
WITH med AS (
    SELECT drive, track_id,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY l) AS ml,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY w) AS mw,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY h) AS mh
    FROM av_labels WHERE label_set = %(label_set)s
    GROUP BY drive, track_id
), w AS (
    SELECT a.drive, a.track_id, a.frame, a.cls, a.l, a.w, a.h, m.ml, m.mw, m.mh,
           LAG(a.l) OVER (PARTITION BY a.drive, a.track_id ORDER BY a.frame) AS prev_l,
           GREATEST(abs(a.l / m.ml - 1), abs(a.w / m.mw - 1), abs(a.h / m.mh - 1)) AS rel_dev
    FROM av_labels a JOIN med m USING (drive, track_id)
    WHERE a.label_set = %(label_set)s
)
SELECT w.drive, w.track_id, w.frame,
       concat('lwh ', round(w.l::numeric, 2), '/', round(w.w::numeric, 2), '/', round(w.h::numeric, 2),
              ' vs median ', round(w.ml::numeric, 2), '/', round(w.mw::numeric, 2), '/', round(w.mh::numeric, 2),
              ' (max rel dev ', round(w.rel_dev::numeric, 3), ', prev l ', round(w.prev_l::numeric, 2), ')') AS detail
FROM w JOIN qa_class_limits c ON c.cls = w.cls
WHERE w.rel_dev > c.size_tol;
