export type Role = "equity_analyst" | "esg_analyst" | "credit_analyst" | "administrator";

export interface User {
  id: string;
  email: string;
  name: string;
  role: Role;
}

export interface DemoUser {
  role: Role;
  label: string;
  api_key: string;
}

export interface DocumentRecord {
  id: string;
  title: string;
  company: string;
  ticker: string | null;
  doc_type: "annual_report" | "esg_report" | "presentation" | "other";
  fiscal_year: number;
  language: string;
  source_url: string | null;
  page_count: number;
  status: "pending" | "processing" | "ready" | "failed";
  error: string | null;
  allowed_roles: string[];
  metadata_json: Record<string, unknown>;
  created_at: string;
  processed_at: string | null;
  chunk_count?: number;
  table_count?: number;
}

export interface FacetCompany {
  company: string;
  years: number[];
  doc_types: string[];
}

export interface Facets {
  companies: FacetCompany[];
  doc_types: string[];
}

export interface Citation {
  evidence_id: string;
  document_id: string;
  document_title: string;
  company: string;
  doc_type: string;
  fiscal_year: number;
  page_number: number;
  excerpt: string;
  source_url: string | null;
}

export interface Fact {
  statement: string;
  metric: string | null;
  period: number | null;
  value: number | null;
  unit: string | null;
  currency: string | null;
  evidence_ids: string[];
  status: "verified" | "partially_supported" | "unsupported" | "unverified" | "calculation";
}

export interface PeriodValue {
  period: number;
  value: number | null;
  unit: string | null;
  currency: string | null;
  document_id: string | null;
  document_title: string | null;
  page_number: number | null;
  evidence_ids: string[];
  status: string;
}

export interface Variance {
  from_period: number;
  to_period: number;
  absolute_change: number;
  percentage_change: number | null;
  direction: "increase" | "decrease" | "unchanged";
  formula: string;
}

export interface MetricComparison {
  metric: string;
  periods: PeriodValue[];
  changes: Variance[];
}

export interface SourceRef {
  document_id: string;
  document_title: string;
  page_number: number;
  value: number | null;
  unit: string | null;
  currency: string | null;
  evidence_id: string | null;
}

export interface Contradiction {
  metric: string;
  period: number;
  description: string;
  source_a: SourceRef;
  source_b: SourceRef;
  relative_difference: number | null;
}

export interface ToolCall {
  tool: string;
  success: boolean;
  latency_ms: number;
  input_summary: Record<string, unknown>;
  output_summary: Record<string, unknown>;
  error: string | null;
}

export interface RoutingInfo {
  intent: string;
  agents_run: string[];
  tool_calls: ToolCall[];
  route_explanation: string;
}

export interface Answer {
  question: string;
  headline: string;
  summary: string;
  refusal: boolean;
  verified_facts: Fact[];
  comparisons: MetricComparison[];
  contradictions: Contradiction[];
  missing_evidence: string[];
  interpretations: string[];
  citations: Citation[];
  routing: RoutingInfo;
  confidence: number;
  model: string | null;
  latency_ms: number | null;
}

export interface ResearchQuery {
  id: string;
  question: string;
  answer: Answer | null;
  status: string;
  intent: string | null;
  model: string | null;
  latency_ms: number | null;
  tool_trace: ToolCall[];
  error: string | null;
  created_at: string;
}

export interface HistoryResponse {
  items: ResearchQuery[];
  total: number;
}

export interface EvalMetrics {
  total_questions: number;
  passed: number;
  pass_rate: number;
  recall_at_k: number;
  precision_at_k: number;
  answer_accuracy: number;
  faithfulness: number;
  citation_correctness: number;
  unsupported_claims: number;
  routing_accuracy: number;
  tool_selection_accuracy: number;
  missing_info_handling: number;
  contradiction_detection: number;
  permission_enforcement: number;
  mean_latency_ms: number;
}

export interface EvalRun {
  id: string;
  status: string;
  dataset_hash: string | null;
  model: string | null;
  git_commit: string | null;
  metrics: EvalMetrics | null;
  report_path: string | null;
  started_at: string;
  finished_at: string | null;
  error: string | null;
}

export interface QuestionResult {
  question_id: string;
  question: string;
  category: string;
  passed: boolean;
  metrics: Record<string, number | boolean | null>;
  failures: string[];
  details: Record<string, unknown>;
}

export interface EvalReport extends EvalRun {
  results: QuestionResult[];
  failure_cases: QuestionResult[];
}
