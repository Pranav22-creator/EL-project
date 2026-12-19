export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  startup_error: string | null;
  algorithm: string;
  dataset_name: string;
  dataset_version: string;
  num_wells: number;
  num_recordings: number;
  disclaimer: string;
}

export interface WellItem {
  well_id: string;
  split: string;
  num_recordings: number;
  abnormal_recordings: number;
  lead_time_recordings: number;
}

export interface RecordingItem {
  recording_id: string;
  well_id: string;
  split: string;
  dominant_event_name: string;
  has_abnormal_event: boolean;
  lead_time_eligible: boolean;
  lead_time_reason: string;
  duration_seconds: number;
}

export interface SensorMeta {
  label: string;
  group: string;
  unit: string;
}

export interface EventProbability {
  class_id: number;
  class_name: string;
  probability: number;
}

export interface ReplayWindow {
  window_idx: number;
  timestamp: string;
  elapsed_seconds: number;
  actual_event: string;
  predicted_class_id: number;
  predicted_event: string;
  confidence: number;
  abnormal_probability: number;
  warning_status: 'NORMAL' | 'WARNING' | 'CRITICAL';
  risk_score: number;
  risk_category: string;
  risk_breakdown: {
    abnormal_probability_points: number;
    sensor_deviation_points: number;
    duration_points: number;
  };
  risk_disclaimer: string;
  consecutive_abnormal_windows: number;
  event_probabilities: EventProbability[];
}

export interface ReplayAlert {
  window_idx: number;
  timestamp: string;
  status: 'WARNING' | 'CRITICAL';
  predicted_event: string;
  confidence: number;
  risk_score: number;
  risk_category: string;
}

export interface ReplayResponse {
  recording_id: string;
  well_id: string;
  split: string;
  num_windows: number;
  selected_sensors: string[];
  sensor_meta: Record<string, SensorMeta>;
  overview_key_sensors: string[];
  timing: {
    dominant_event: string;
    first_warning_time: string | null;
    first_critical_time: string | null;
    first_critical_idx: number | null;
    event_start_time: string | null;
    event_start_idx: number | null;
    lead_time_available: boolean;
    lead_time_seconds: number | null;
    lead_time_minutes: number | null;
    lead_time_reason: string;
    outcome: string;
  };
  windows: ReplayWindow[];
  sensor_series: Record<string, string | number | null>[];
  alerts: ReplayAlert[];
}

export interface ShapExplanation {
  window_idx: number;
  timestamp: string;
  predicted_event: string;
  confidence: number;
  top_sensors: {
    sensor: string;
    label: string;
    group: string;
    impact: number;
    abs_impact: number;
    effect: 'Increased' | 'Decreased';
    main_behaviour: string;
  }[];
  top_features: {
    feature: string;
    label: string;
    sensor: string;
    impact: number;
    abs_impact: number;
    effect: 'Increased' | 'Decreased';
  }[];
  plain_english_explanation: string;
  note: string;
}

export interface PerformanceResponse {
  evaluated_at_utc: string;
  model: {
    algorithm: string;
    xgboost_version: string;
    training_seconds: number;
    hyperparameters: Record<string, number | boolean>;
  };
  dataset: {
    name: string;
    version: string;
    num_wells: number;
    num_recordings: number;
    total_raw_observations: number;
    total_clean_observations: number;
    selected_sensors: string[];
    features_per_sensor: number;
    num_features: number;
    window_size_seconds: number;
    step_size_seconds: number;
  };
  splits: {
    train: { num_wells: number; wells: string[]; num_windows: number };
    test: { num_wells: number; wells: string[]; num_windows: number };
  };
  test_metrics: {
    num_samples: number;
    accuracy: number;
    precision: number;
    recall: number;
    macro_f1: number;
    weighted_f1: number;
    false_alarm_rate: number;
    missed_event_rate: number;
    abnormal_detection_recall: number;
    confusion_matrix: number[][];
    class_labels: { class_id: number; class_name: string }[];
    per_class: {
      class_id: number;
      class_name: string;
      support: number;
      precision: number;
      recall: number;
      f1_score: number;
    }[];
  };
  cross_well: {
    n_folds: number;
    total_wells: number;
    overall: {
      accuracy: number;
      precision: number;
      recall: number;
      macro_f1: number;
      weighted_f1: number;
      false_alarm_rate: number;
    };
    folds: {
      fold: number;
      num_test_wells: number;
      num_test_windows: number;
      accuracy: number;
      macro_f1: number;
      weighted_f1: number;
      false_alarm_rate: number;
    }[];
    per_well_results: {
      well_id: string;
      split: string;
      num_recordings: number;
      num_windows: number;
      accuracy: number;
      weighted_f1: number;
    }[];
  };
  early_warning: {
    total_recordings: number;
    total_event_recordings: number;
    total_normal_recordings: number;
    detected_early: number;
    detected_late: number;
    detected_no_lead_time: number;
    missed_events: number;
    false_warnings: number;
    normal_false_alarm_rate: number;
    lead_time_stats: {
      count: number;
      mean_seconds: number | null;
      median_seconds: number | null;
      min_seconds: number | null;
      max_seconds: number | null;
      mean_minutes: number | null;
      median_minutes: number | null;
    };
  };
  global_shap: {
    samples_used: number;
    top_sensors: {
      sensor: string;
      label: string;
      group: string;
      importance: number;
      share_pct: number;
    }[];
    note: string;
  };
  severity_disclaimer: string;
}
