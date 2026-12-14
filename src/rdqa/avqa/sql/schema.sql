-- Tracked 3D labels (one row per object per frame) and the per-class limits used by the checks.
CREATE TABLE IF NOT EXISTS av_labels (
    label_set   text    NOT NULL,      -- 'clean' | 'corrupted_seed<N>' | test sets
    drive       text    NOT NULL,
    track_id    integer NOT NULL,
    frame       integer NOT NULL,
    t           double precision NOT NULL,   -- seconds since the first frame of the drive
    cls         text    NOT NULL,
    h double precision, w double precision, l double precision,
    x double precision, y double precision, z double precision, yaw double precision,       -- ego (Velodyne) frame
    xw double precision, yw double precision, zw double precision, yaww double precision,   -- world frame
    ego_yaw double precision,
    occlusion   integer,
    truncation  integer
);
CREATE INDEX IF NOT EXISTS av_labels_track ON av_labels (label_set, drive, track_id, frame);
CREATE INDEX IF NOT EXISTS av_labels_frame ON av_labels (label_set, drive, frame);

CREATE TABLE IF NOT EXISTS qa_class_limits (
    cls        text PRIMARY KEY,
    vmax_mps   double precision NOT NULL,  -- fastest plausible speed for the class
    spike_m    double precision NOT NULL,  -- max distance from the position interpolated between neighbours
    size_tol   double precision NOT NULL   -- max relative deviation of l/w/h from the track median
);
