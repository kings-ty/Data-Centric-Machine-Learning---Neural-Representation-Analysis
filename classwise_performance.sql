-- QUERY: train_labels_for_subset
-- The runner loads selected manifest IDs into a temporary in-memory table.
SELECT l.id,l.class_id,l.value
FROM temp.selected_ids s
JOIN main.labels AS l INDEXED BY sqlite_autoindex_labels_1
  ON l.split='train' AND l.id=s.id;

-- QUERY: effective_train_support
-- For masked experiments this table contains only retained observed labels.
WITH support AS (
    SELECT class_id,SUM(value=1) AS positive,SUM(value=0) AS negative
    FROM temp.effective_labels GROUP BY class_id
)
SELECT c.class_id,c.name,
       COALESCE(s.positive,0) AS positive,
       COALESCE(s.negative,0) AS negative,
       :image_count-COALESCE(s.positive,0)-COALESCE(s.negative,0) AS unknown
FROM main.classes c LEFT JOIN support s ON s.class_id=c.class_id
ORDER BY c.position;

-- QUERY: validation_support
WITH support AS (
    SELECT class_id,SUM(value=1) AS positive,SUM(value=0) AS negative
    FROM main.labels WHERE split='validation' GROUP BY class_id
)
SELECT c.class_id,c.name,
       COALESCE(s.positive,0) AS positive,
       COALESCE(s.negative,0) AS negative,
       :image_count-COALESCE(s.positive,0)-COALESCE(s.negative,0) AS unknown
FROM main.classes c LEFT JOIN support s ON s.class_id=c.class_id
ORDER BY c.position;
