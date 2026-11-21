export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  startup_error: string | null;
  model_family: string;
  dataset_name: string;
  dataset_version: string;
  num_wells: number;
  num_recordings: number;
  selected_sensors: string[];
  disclaimer: string;
}

export interface WellSummary {
  well_id: string;
  split: string;
  is_unseen_test: boolean;
  num_recordings: number;
  abnormal_recordings: number;
  lead_time_eligible_recordings: number;
  total_observations: number;
  total_duration_seconds: number;
  event_classes: number[];
  event_names: string[];
}

export interface RecordingSummary {
  recording_id: string;
  well_id: string;
  split: string;
  is_unseen_test: boolean;
  relative_path: string;
  num_observations: number;
  duration_seconds: number;
  has_normal: boolean;
  transient_codes: number[];
  steady_event_codes: number[];
  mapped_classes: number[];
  dominant_event_class: number;
  dominant_event_name: string;
  has_abnormal_event: boolean;
  lead_time_eligible: boolean;
  lead_time_reason: string;
  event_start_time: string | null;
  transient_start_time: string | null;
}

export interface ClassProb {
  class_id: number;
  class_name: string;
  probability: number;
}

export interface ReplayWindow {
  window_idx: number;
  window_start: string;
  window_end: string;
  elapsed_seconds: number;
  actual_raw_label: number;
  actual_class_id: number;
  actual_class_name: string;
  is_transient_truth: boolean;
  is_steady_event_truth: boolean;
  predicted_encoded_idx: number;
  predicted_class_id: number;
  predicted_event: string;
  confidence: number;
  abnormal_probability: number;
  consecutive_abnormal_windows: number;
  consecutive_warning_windows: number;
  warning_status: string;
  raw_warning_stage: string;
  is_reliable_warning: boolean;
  sensor_deviation_score: number;
  risk_score: number;
  risk_category: string;
  risk_components: {
    abnormal_probability_term: number;
    sensor_deviation_term: number;
    temporal_persistence_term: number;
  };
  risk_disclaimer: string;
  class_probabilities: ClassProb[];
}

export interface ReplayAlert {
  window_idx: number;
  timestamp: string;
  elapsed_seconds: number;
  status: string;
  predicted_event: string;
  confidence: number;
  abnormal_probability: number;
  risk_score: number;
  risk_category: string;
}

export interface ReplayTiming {
  has_abnormal_event: boolean;
  dominant_event_class: number;
  dominant_event_name: string;
  transient_start_time: string | null;
  event_start_time: string | null;
  first_reliable_warning_time: string | null;
  first_reliable_warning_window_idx: number | null;
  lead_time_available: boolean;
  lead_time_seconds: number | null;
  lead_time_minutes: number | null;
  lead_time_reason: string;
  outcome: string;
  num_warning_windows: number;
  max_abnormal_probability: number;
}

export interface ReplayResponse {
  recording_id: string;
  well_id: string;
  split: string;
  num_windows: number;
  window_size_seconds: number;
  step_size_seconds: number;
  selected_sensors: string[];
  validation_log: Record<string, unknown>;
  timing: ReplayTiming;
  windows: ReplayWindow[];
  sensor_series: Record<string, string | number | null>[];
  alerts: ReplayAlert[];
}

export interface ShapFeatureContrib {
  feature: string;
  sensor: string;
  metric: string;
  feature_value: number | null;
  shap_value: number;
  abs_shap: number;
  direction: 'positive' | 'negative';
}

export interface ShapSensorContrib {
  sensor: string;
  net_shap: number;
  abs_shap: number;
  direction: 'positive' | 'negative';
  primary_feature: string;
  primary_metric: string;
  primary_feature_shap: number;
}

export interface LocalShapResponse {
  recording_id: string;
  well_id: string;
  window_idx: number;
  timestamp: string;
  predicted_event: string;
  confidence: number;
  risk_score: number;
  risk_category: string;
  warning_status: string;
  abnormal_probability: number;
  base_value: number;
  top_features: ShapFeatureContrib[];
  top_sensors: ShapSensorContrib[];
  plain_language_explanation: string;
  scientific_note: string;
}

export interface GlobalShapResponse {
  samples_used: number;
  feature_importance: {
    feature: string;
    sensor: string;
    metric: string;
    mean_abs_shap: number;
  }[];
  sensor_importance: {
    sensor: string;
    mean_abs_shap: number;
    relative_share_pct: number;
    top_feature: string;
  }[];
  scientific_note: string;
}

export interface PerClassMetric {
  encoded_idx: number;
  class_id: number;
  class_name: string;
  support: number;
  predicted_count: number;
  precision: number;
  recall: number;
  f1_score: number;
  pr_auc: number | null;
}

export interface ClassificationMetrics {
  num_samples: number;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_precision: number;
  weighted_recall: number;
  weighted_f1: number;
  macro_pr_auc: number | null;
  abnormal_binary_pr_auc: number | null;
  false_positive_rate: number;
  false_negative_rate: number;
  abnormal_recall: number;
  abnormal_precision: number;
  binary_confusion: { tn: number; fp: number; fn: number; tp: number };
  confusion_matrix: number[][];
  class_labels: { encoded_idx: number; class_id: number; class_name: string }[];
  per_class: PerClassMetric[];
}

export interface LeadTimeStats {
  count: number;
  mean_seconds: number | null;
  median_seconds: number | null;
  min_seconds: number | null;
  max_seconds: number | null;
  mean_minutes: number | null;
  median_minutes: number | null;
}

export interface EarlyWarningSummary {
  total_recordings: number;
  total_abnormal_event_recordings: number;
  total_normal_recordings: number;
  events_detected_early: number;
  events_detected_late: number;
  events_detected_lead_time_unavailable: number;
  total_events_detected: number;
  events_missed: number;
  event_detection_rate: number;
  normal_false_warnings: number;
  normal_true_negatives: number;
  normal_false_alarm_rate: number;
  lead_time_all_measurable_stats: LeadTimeStats;
  lead_time_positive_early_stats: LeadTimeStats;
  lead_time_values_seconds: number[];
  per_recording: {
    recording_id: string;
    well_id: string;
    num_windows: number;
    has_abnormal_event: boolean;
    dominant_event_class: number;
    dominant_event_name: string;
    outcome: string;
    first_reliable_warning_time: string | null;
    transient_start_time: string | null;
    event_start_time: string | null;
    lead_time_available: boolean;
    lead_time_seconds: number | null;
    lead_time_minutes: number | null;
    lead_time_reason: string;
    num_warning_windows: number;
    max_abnormal_probability: number;
  }[];
}

export interface ValidationBundle {
  evaluation_summary: {
    evaluated_at_utc: string;
    dataset: {
      name: string;
      version: string;
      source_uci_url: string;
      source_github_url: string;
      figshare_doi: string;
      num_unique_wells: number;
      inspected_recordings: number;
      total_observations: number;
      selected_sensors: string[];
      num_features: number;
    };
    splits: Record<
      string,
      {
        num_wells: number;
        wells: string[];
        num_recordings: number;
        num_windows: number;
        class_distribution: Record<string, number>;
      }
    >;
    final_test_metrics: ClassificationMetrics;
    generalization_summary: {
      trainval_macro_f1: number;
      unseen_test_macro_f1: number;
      cross_well_oof_macro_f1: number;
      gap_trainval_minus_test: number;
      gap_trainval_minus_oof: number;
    };
    risk_summary: {
      disclaimer: string;
      weights: Record<string, number>;
      category_counts: Record<string, number>;
      true_normal_mean: number | null;
      true_normal_median: number | null;
      true_abnormal_mean: number | null;
      true_abnormal_median: number | null;
    };
    generated_figures: string[];
    limitations: string[];
  };
  cross_well: {
    n_folds: number;
    total_wells: number;
    overall_oof_metrics: ClassificationMetrics;
    fold_summaries: {
      fold: number;
      num_train_wells: number;
      num_test_wells: number;
      test_wells: string[];
      num_test_windows: number;
      accuracy: number;
      macro_f1: number;
      weighted_f1: number;
      abnormal_recall: number;
      false_positive_rate: number;
    }[];
    per_well_results: {
      well_id: string;
      split_assignment: string;
      num_recordings: number;
      num_windows: number;
      event_classes: number[];
      event_names: string[];
      accuracy: number;
      macro_f1_present_classes: number;
      weighted_f1: number;
      abnormal_recall: number | null;
      false_positive_rate: number | null;
    }[];
    generalization_summary: {
      trainval_macro_f1: number;
      unseen_test_macro_f1: number;
      cross_well_oof_macro_f1: number;
      gap_trainval_minus_test: number;
      gap_trainval_minus_oof: number;
    };
  };
  early_warning: {
    unseen_test_split: EarlyWarningSummary;
    unseen_val_and_test_combined: EarlyWarningSummary;
  };
}

export interface ModelComparisonResponse {
  model_family: string;
  selection_rationale: string;
  tuning_candidates: {
    name: string;
    hyperparameters: Record<string, number>;
    best_iteration: number;
    training_seconds: number;
    train_metrics: Record<string, number>;
    val_metrics: Record<string, number>;
  }[];
  stages: {
    key: string;
    label: string;
    hyperparameters: Record<string, number>;
    training_seconds: number;
    val_metrics: Record<string, number> | null;
    test_metrics: ClassificationMetrics;
  }[];
}

export interface ErrorExample {
  well_id: string;
  recording_id: string;
  window_idx: number;
  timestamp: string;
  actual_class_id: number;
  actual_class: string;
  is_transient_truth: boolean;
  predicted_class_id: number;
  predicted_class: string;
  confidence: number;
  abnormal_probability: number;
  risk_score: number;
  contributing_sensors: ShapSensorContrib[];
  explanation: string;
}

export interface ErrorAnalysisResponse {
  counts: {
    total_test_windows: number;
    correct_abnormal_detections: number;
    false_alarms: number;
    missed_events: number;
    low_confidence_under_60pct: number;
  };
  correct_detections: ErrorExample[];
  false_alarms: ErrorExample[];
  missed_events: ErrorExample[];
  low_confidence_predictions: ErrorExample[];
}

