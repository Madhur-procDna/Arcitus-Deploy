'use client';

import React, { useMemo, useRef } from 'react';
import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from 'chart.js';
import { Bar, Doughnut, Line, Scatter } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Tooltip,
  Legend,
  Filler,
);

export type ChartKind = 'bar' | 'pie' | 'line' | 'scatter';

export interface ChartPayload {
  kind: ChartKind;
  data: Record<string, unknown>[];
  title?: string;
  description?: string;
  lineSeriesKeys?: string[];
  yAxisLabel?: string;
}

/** Structured chart recommendation from LLM JSON response (Task 4 format). */
export interface ChartRecommendation {
  show_chart: boolean;
  chart_type: 'bar' | 'line' | 'pie' | 'scatter' | 'donut' | 'none';
  x_axis: string;
  y_axis: string;
  title: string;
  rationale: string;
}

/** ProcDNA chart color palette (from shared brand swatches). */
/** ProcDNA chart color palette — modern, vibrant, and distinct. */
const PALETTE = [
  '#005CD9', // Arcutis Primary Blue
  '#008CE3', // Mid-tone Blue
  '#2C8C8C', // Teal
  '#D6454A', // Soft Red
  '#57C785', // Emerald
  '#FF8D1A', // Orange
  '#8E44AD', // Purple
  '#F39C12', // Dark Orange
  '#2ECC71', // Green
  '#3498DB', // Light Blue
  '#E74C3C', // Red
  '#16A085', // Dark Teal
];

function num(v: unknown): number {
  if (typeof v === 'number') return Number.isFinite(v) ? v : 0;
  const parsed = Number(String(v ?? '').replace(/,/g, '').trim());
  return Number.isFinite(parsed) ? parsed : 0;
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return `rgba(0,0,0,${alpha})`;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

const _MONTHS = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'] as const;

/**
 * Parse a month-year label such as "Jan 2025", "Jan '25", "jan_25", "jan25" → timestamp.
 * Never delegates to Date.parse (which treats "Jan 25" as January 25th, giving wrong year).
 */
function parseMonthTime(value: unknown): number | null {
  const s = String(value ?? '').trim();
  if (!s) return null;
  // Normalise separators so "jan_25", "jan-25", "jan25", "jan '25", "jan 2025" all match
  const norm = s.replace(/[_\-']/g, ' ').replace(/\s+/g, ' ').trim();
  const m = norm.match(/^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*(\d{2,4})$/i);
  if (m) {
    const monthIdx = _MONTHS.indexOf(m[1].slice(0, 3).toLowerCase() as typeof _MONTHS[number]);
    if (monthIdx === -1) return null;
    const yy = Number(m[2]);
    const year = yy < 100 ? 2000 + yy : yy;
    return new Date(year, monthIdx, 1).getTime();
  }
  // ISO date strings only (YYYY-MM or YYYY-MM-DD) — avoids ambiguous Date.parse
  const iso = s.match(/^(\d{4})-(\d{1,2})(?:-\d{1,2})?/);
  if (iso) {
    return new Date(Number(iso[1]), Number(iso[2]) - 1, 1).getTime();
  }
  return null;
}

/** Format a month-year value as "Jan 2025". */
function formatMonthLabel(value: unknown): string {
  const s = String(value ?? '').trim();
  const t = parseMonthTime(s);
  if (t === null) return s;
  const d = new Date(t);
  const mon = d.toLocaleDateString('en-US', { month: 'short' });
  return `${mon} ${d.getFullYear()}`;
}

function looksLikeTimeKey(key: string): boolean {
  return /month|date|period|time|calendar/i.test(key);
}

function looksLikeMetricKey(key: string): boolean {
  return /trx|rx|prescriptions?|scripts?|volume|total|count|value|amount/i.test(key) && !looksLikePercentageColumn(key);
}

function norm(rows: Record<string, unknown>[]): { label: string; value: number }[] {
  return rows.map((r) => {
    if ('name' in r && 'value' in r) return { label: formatMonthLabel(r.name), value: num(r.value) };
    const entries = Object.entries(r);
    const timeEntry = entries.find(([k, v]) => looksLikeTimeKey(k) || parseMonthTime(v) !== null);
    const metricEntry = entries.find(([k, v]) => looksLikeMetricKey(k) && parseMonthTime(v) === null);
    if (timeEntry && metricEntry) {
      return { label: formatMonthLabel(timeEntry[1]), value: num(metricEntry[1]) };
    }
    return { label: formatMonthLabel(entries[0]?.[1]), value: num(entries[1]?.[1]) };
  });
}

/** True when column name suggests a % / share metric — pie slices must use raw TRx, not these. */
function looksLikePercentageColumn(name: string): boolean {
  const n = name.toLowerCase();
  if (/\bpct\b|percent|share_pct|_pct$|market_share|penetration/i.test(n)) return true;
  if (n.includes('share') && (n.includes('pct') || n.endsWith('%'))) return true;
  return false;
}

/** Normalize header for fuzzy match (LLM axis hints vs DB/snake_case keys). */
function normHeader(s: string): string {
  return s.toLowerCase().replace(/[\s-]+/g, '_').replace(/_+/g, '_');
}

/**
 * Map chart_recommendation x_axis / y_axis hint to an actual row key.
 * Exact mismatches produced all-zero series (empty bars, Y-axis ~0–1).
 */
function resolveDataColumnKey(sampleRow: Record<string, unknown>, hint: string): string {
  const keys = Object.keys(sampleRow);
  const h = (hint || '').trim();
  if (!h) return keys[0] ?? '';
  if (keys.includes(h)) return h;
  const hl = h.toLowerCase();
  const ci = keys.find((k) => k.toLowerCase() === hl);
  if (ci) return ci;
  const hn = normHeader(h);
  const nrm = keys.find((k) => normHeader(k) === hn);
  if (nrm) return nrm;

  if (hl === 'name' || hl === 'label' || hl === 'category' || hl === 'x') {
    // "segment", "group", "flag" columns are always label columns; try them first.
    const segmentLike = keys.find((k2) => /^(?:segment|group|flag|target|category)$/i.test(k2));
    if (segmentLike) return segmentLike;
    // Broader label pattern — but exclude pure-count columns like "hcp_count".
    const k = keys.find((k2) =>
      /hcp|provider|physician|prescriber|doctor|name|city|state|region|specialty|month|year|date|period|time|category|label/i.test(k2) &&
      !/count|sum|total|trx|nrx|units|vol|share|ratio|perc/i.test(k2)
    );
    if (k) return k;
  }
  if (hl === 'value' || hl === 'trx' || hl === 'count' || hl === 'amount' || hl === 'y') {
    // Priority 1: pure TRx / prescription volume columns (e.g. zoryve_trx, total_trx)
    // Must match before generic "count" columns like hcp_count.
    const trxVolume = keys.find(
      (k2) =>
        /trx|nrx|prescriptions?|scripts|volume/i.test(k2) &&
        !looksLikePercentageColumn(k2) &&
        !/_count$/i.test(k2),
    );
    if (trxVolume) return trxVolume;
    // Priority 2: total / aggregate columns
    const totalCol = keys.find(
      (k2) =>
        /^total_|_total$|total_all/i.test(k2) &&
        !looksLikePercentageColumn(k2),
    );
    if (totalCol) return totalCol;
    // Priority 3: any numeric-looking column that isn't a pure entity count or %
    const k = keys.find(
      (k2) =>
        /count|value|amount/i.test(k2) &&
        !looksLikePercentageColumn(k2) &&
        !/_count$/i.test(k2),
    );
    if (k) return k;
    // Fallback: pick any value-like column even if it might be a percentage
    const valueLike = keys.find(k2 => /trx|rx|prescriptions?|scripts|volume|total|nrx|count|value|amount/i.test(k2));
    if (valueLike) return valueLike;
    // Hard fallback: pick the first column that doesn't look like a name
    const fallback = keys.find(k2 => !/hcp|provider|physician|prescriber|doctor|name|city|state|region|specialty|month|year|date|period|time|category|label/i.test(k2));
    if (fallback) return fallback;
  }
  return h;
}

/**
 * For pie charts, pick a TRx volume column when the model chose a % column (avoids ~50/50
 * donuts from two similar penetration % like 26.66 vs 26.92).
 */
function resolvePieValueColumnKey(
  sampleRow: Record<string, unknown>,
  xAxis: string,
  yAxis: string,
): string {
  // Skip override if yAxis is already a proper TRx/volume column.
  const yAxisIsTrx = /trx|nrx|prescriptions?|scripts|volume/i.test(yAxis) && !/_count$/i.test(yAxis);
  if (!looksLikePercentageColumn(yAxis) && yAxisIsTrx) return yAxis;

  const keys = Object.keys(sampleRow);
  const preferred = [
    'zoryve_q1_26_trx',
    'zoryve_q4_25_trx',
    'zoryve_trx',
    'zoryve_trx_q1',
    'total_zoryve_trx',
  ];
  for (const k of preferred) {
    if (keys.includes(k) && k !== xAxis && num(sampleRow[k]) >= 0) return k;
  }

  const byHeuristic = keys.find(
    (k) =>
      k !== xAxis &&
      k !== yAxis &&
      !looksLikePercentageColumn(k) &&
      /zoryve/i.test(k) &&
      /trx|rx|volume|scripts|prescription/i.test(k),
  );
  if (byHeuristic) return byHeuristic;

  const anyVolume = keys.find(
    (k) =>
      k !== xAxis &&
      k !== yAxis &&
      !looksLikePercentageColumn(k) &&
      /trx|volume|count|scripts|rx$/i.test(k) &&
      num(sampleRow[k]) > 0,
  );
  return anyVolume ?? yAxis;
}

function formatYAxisLabel(key: string): string {
  if (!key) return 'Value';
  return titleCaseFromKey(key);
}

function titleCaseFromKey(key: string): string {
  if (!key) return '';
  const kl = key.toLowerCase();
  // Overrides for specific internal names
  if (kl === 'other_bnst_incl_tcs_trx' || kl === 'other_bnst_trx') return 'Other BNST TRx';
  if (kl === 'zoryve_trx') return 'ZORYVE TRx';
  if (kl === 'total_2025_trx' || kl === 'all_brand_trx') return 'Total 2025 TRx';
  if (kl === 'hcp_name') return 'HCP Name';
  if (kl === 'npi_id') return 'NPI';
  if (kl === 'primary_specialty') return 'Specialty';

  // Handle payer mix share columns: centene_share_pct -> Centene Share (%)
  if (kl.endsWith('_share_pct')) {
    return kl
      .replace('_share_pct', ' Share (%)')
      .replace(/\b\w/g, (c) => c.toUpperCase());
  }

  return key
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(/\bTrx\b/g, 'TRx')
    .replace(/\bBnst\b/g, 'BNST')
    .replace(/\bTcs\b/g, 'TCS')
    .replace(/\bHcp\b/g, 'HCP')
    .replace(/\bNpi\b/g, 'NPI')
    .replace(/\bHco\b/g, 'HCO')
    .replace(/\bPct\b/g, '(%)')
    .trim();
}

function looksLikeTotalKey(key: string): boolean {
  return /^(total|all)_|_total$|overall|grand_total/i.test(key);
}

function isNumericLikeColumn(rows: Record<string, unknown>[], key: string): boolean {
  if (!rows.length) return false;
  // ZIP/postal codes and long numeric identifiers should not behave as quantitative metrics.
  if (/^(zip|postal|hcp_npi|npi)$/i.test(key) || /\.?npi(?:_|$)/i.test(key)) return false;
  let numericCount = 0;
  let checkedCount = 0;
  for (const row of rows.slice(0, Math.min(rows.length, 25))) {
    const value = row[key];
    if (value == null || value === '') continue;
    checkedCount++;
    if (typeof value === 'number' && Number.isFinite(value)) {
      numericCount++;
    } else {
      const s = String(value).replace(/,/g, '').trim();
      const parsed = parseFloat(s);
      if (!isNaN(parsed) && s.length > 0) numericCount++;
    }
  }
  return checkedCount > 0 && numericCount / checkedCount >= 0.8;
}

/** Payer mix / segmented columns often have sparse blanks — tolerate lower fill rate. */
function likelyMultiSeriesMetricKey(key: string): boolean {
  const n = key.toLowerCase();
  return (
    /payer|commercial|medicare|medicaid|cash|coupon|copay|pap|assist|benefit|tier|formulary|pbm|mco/.test(
      n,
    ) || /_trx$|trx_|_nrx$|nrx_|zoryve|bnst|tcs_/.test(n)
  );
}

function isNumericLikeColumnForStack(rows: Record<string, unknown>[], key: string): boolean {
  if (!rows.length) return false;
  if (/^(zip|postal|hcp_npi|npi)$/i.test(key) || /\.?npi(?:_|$)/i.test(key)) return false;
  const threshold = likelyMultiSeriesMetricKey(key) ? 0.5 : 0.8;
  let numericCount = 0;
  let checkedCount = 0;
  for (const row of rows.slice(0, Math.min(rows.length, 25))) {
    const value = row[key];
    if (value == null || value === '') continue;
    checkedCount++;
    if (typeof value === 'number' && Number.isFinite(value)) {
      numericCount++;
    } else {
      const s = String(value).replace(/,/g, '').trim();
      const parsed = parseFloat(s);
      if (!isNaN(parsed) && s.length > 0) numericCount++;
    }
  }
  return checkedCount > 0 && numericCount / checkedCount >= threshold;
}

function pickStableBarLabelColumnKey(rows: Record<string, unknown>[]): string {
  const keys = Object.keys(rows[0] ?? {});
  if (!keys.length) return '';
  const nonNumeric = keys.filter((k) => !isNumericLikeColumnForStack(rows, k));
  const candidates = nonNumeric.length > 0 ? nonNumeric : keys;
  const priority: RegExp[] = [
    /^hcp_name$/i,
    /^(segment|category|month|period|calendar|date)/i,
    /^(region|territory|area|district|market|hco_name)$/i,
    /^state$/i,
    /^city$/i,
    /label|name|cat$/i,
    /^npi_id$/i, // NPI is last resort for labels
  ];
  for (const rx of priority) {
    const hit = candidates.find((k) => rx.test(k));
    if (hit) return hit;
  }
  const sorted = [...candidates].sort((a, b) => a.localeCompare(b));
  return sorted[0] ?? keys[0];
}

function findStackableMetricKeys(rows: Record<string, unknown>[], labelKey: string): string[] {
  const keys = Object.keys(rows[0] ?? {});
  const DEMOGRAPHIC_COLS =
    /^(city|state|region|area|zip|postal|npi|specialty|target|hco|practice|address|country|territory)/i;
  return keys
    .filter(
      (k) =>
        k !== labelKey &&
        isNumericLikeColumnForStack(rows, k) &&
        !looksLikeTotalKey(k) &&
        !DEMOGRAPHIC_COLS.test(k) &&
        !/id$|_id$|rank|decile|q[1-4]_\d{2}_target/i.test(k),
    )
    .sort((a, b) => a.localeCompare(b));
}

function tableSupportsStackedBars(rows: Record<string, unknown>[] | null | undefined): boolean {
  if (!rows || rows.length < 2) return false;
  const labelKey = pickStableBarLabelColumnKey(rows);
  if (!labelKey) return false;
  return findStackableMetricKeys(rows, labelKey).length >= 2;
}

function resolveStackedBarData(
  rows: Record<string, unknown>[] | null | undefined,
  chart: ChartPayload,
  rec?: ChartRecommendation,
): { labels: string[]; datasets: { label: string; data: number[]; backgroundColor: string }[] ; yAxisSuggested?: string } | null {
  if (!rows || rows.length < 2 || chart.kind !== 'bar') return null;

  // Skip stacking for "Top N HCP" rankings unless it's an explicit breakdown query
  const isHcpRanking = rows && rows.length > 0 && ('hcp_name' in rows[0] || 'hcp_npi' in rows[0] || 'npi_id' in rows[0]);
  const isBreakdownQuery = (chart.title || '').toLowerCase().match(/mix|breakdown|share|split|break\s*out/);
  if (isHcpRanking && !isBreakdownQuery) return null;

  const row0 = rows[0];
  const keys = Object.keys(row0);
  if (keys.length < 2) return null;

  let labelKey = rec?.x_axis?.trim()
    ? resolveDataColumnKey(row0, rec.x_axis)
    : pickStableBarLabelColumnKey(rows);
  
  if (!labelKey || isNumericLikeColumnForStack(rows, labelKey)) {
    labelKey = pickStableBarLabelColumnKey(rows);
  }
  if (!labelKey) return null;

  let candidateMetrics = findStackableMetricKeys(rows, labelKey);
  
  // If no stackable metrics found, but we have a chart request, try to find ANY numeric column
  if (candidateMetrics.length === 0) {
    candidateMetrics = keys.filter(k => k !== labelKey && !isNumericLikeColumnForStack(rows, k) === false);
  }

  if (candidateMetrics.length === 0) return null;
  const capped = candidateMetrics.slice(0, 12);

  // Sort rows by total volume (sum of all metrics in the stack) for descending order
  const sortedRows = [...rows].sort((a, b) => {
    const sumA = capped.reduce((s, m) => s + num(a[m]), 0);
    const sumB = capped.reduce((s, m) => s + num(b[m]), 0);
    return sumB - sumA;
  });

  const labels = sortedRows.map((r) => String(r[labelKey] ?? '').trim());
  if (labels.every((l) => !l)) return null;

  const allShare = capped.every((k) => looksLikePercentageColumn(k));
  const yAxisSuggested = allShare ? 'Share (%)' : 'TRx / volume';

  const datasets = capped.map((metric, idx) => {
    const dsLabel = titleCaseFromKey(metric);
    const dsData = sortedRows.map((r) => num(r[metric]));
    // If only one metric, give each bar a different color. 
    // Otherwise, each metric (dataset) gets its own uniform color for stacking.
    const bgColor = capped.length === 1 
      ? dsData.map((_, i) => PALETTE[i % PALETTE.length]) 
      : PALETTE[idx % PALETTE.length];

    return {
      label: dsLabel,
      data: dsData,
      backgroundColor: bgColor as any,
    };
  });

  return { labels, datasets, yAxisSuggested };
}

/**
 * Convert a data_table (from LLM JSON response) + chart_recommendation
 * into a ChartPayload for rendering.
 */
function chartRecToPayload(
  rec: ChartRecommendation,
  dataTable: Record<string, unknown>[] | null | undefined,
): ChartPayload | null {
  if (!rec.show_chart || rec.chart_type === 'none') return null;
  const minPts = rec.chart_type === 'bar' ? 1 : 2;
  if (!dataTable || dataTable.length < minPts) return null;

  const row0 = dataTable[0];
  let xKey = resolveDataColumnKey(row0, rec.x_axis);
  let yKey = resolveDataColumnKey(row0, rec.y_axis);
  // Trend fix: if the LLM swapped axes, force time/month onto X and TRx/volume onto Y.
  if (
    rec.chart_type === 'line' &&
    parseMonthTime(row0[yKey]) !== null &&
    parseMonthTime(row0[xKey]) === null
  ) {
    const oldX = xKey;
    xKey = yKey;
    yKey = oldX;
  }
  if (rec.chart_type === 'line' && parseMonthTime(row0[xKey]) === null) {
    const timeKey = Object.keys(row0).find((k) => looksLikeTimeKey(k) || parseMonthTime(row0[k]) !== null);
    const metricKey = Object.keys(row0).find((k) => k !== timeKey && looksLikeMetricKey(k));
    if (timeKey && metricKey) {
      xKey = timeKey;
      yKey = metricKey;
    }
  }
  const isPieType = rec.chart_type === 'pie' || rec.chart_type === 'donut';
  if (isPieType) {
    yKey = resolvePieValueColumnKey(row0, xKey, yKey);
  }

  let data: Record<string, unknown>[] = dataTable.map((row) => ({
    name: formatMonthLabel(row[xKey] ?? ''),
    value: num(row[yKey]),
  }));
  if (rec.chart_type === 'line') {
    data.sort((a, b) => (parseMonthTime(a.name) ?? 0) - (parseMonthTime(b.name) ?? 0));
  }
  // For pie/donut charts, drop rows with a blank label — mixed result tables (e.g. segment
  // rows + HCP detail rows) produce entries with no segment name that create phantom
  // legend swatches.
  if (isPieType) {
    data = data.filter((r) => String(r.name ?? '').trim().length > 0);
  }

  const sumAbs = data.reduce((s, r) => s + Math.abs(num(r.value)), 0);
  const anyLabel = data.some((r) => String(r.name ?? '').trim().length > 0);
  if (sumAbs === 0 || !anyLabel) {
    return null;
  }

  return {
    kind: rec.chart_type as ChartKind,
    data,
    title: rec.title,
    description: rec.rationale,
    yAxisLabel: formatYAxisLabel(yKey),
  };
}

/**
 * Return a display-safe chart title.
 * Rejects titles that look like raw user queries (contain "?", start with quotes,
 * or are longer than 80 chars without a newline), falling back to a chart-type label.
 */
function titleOf(chart: ChartPayload, stackedData?: { labels: string[]; datasets: { label: string }[] } | null): string {
  const raw = (chart.title || '').trim();
  const looksLikeQuery =
    raw.includes('?') ||
    raw.startsWith('"') ||
    raw.startsWith("'") ||
    raw.length > 80 ||
    /^(show|are|is|what|which|who|how|give|list|find|tell|do|does|can)/i.test(raw);
  
  if (!raw || looksLikeQuery) {
    // For stacked bars, build a smarter fallback
    if (chart.kind === 'bar' && stackedData && stackedData.labels.length > 0) {
      const n = stackedData.labels.length;
      const allShare = stackedData.datasets.every(d => looksLikePercentageColumn(d.label));
      const metricLabel = allShare ? 'Payer Share (%)' : 'TRx Volume';
      return `Top ${n} HCPs by ${metricLabel}`;
    }
    
    // For line charts, try to be more descriptive if we have a metric name
    if (chart.kind === 'line') {
      const metric = chart.yAxisLabel && chart.yAxisLabel !== 'Value' ? chart.yAxisLabel : 'TRx Trend';
      return `Monthly ${metric} Over Time`;
    }

    if (chart.kind === 'pie') {
      return `Breakdown by ${chart.description || 'Category'}`;
    }

    const kindLabels: Record<string, string> = {
      bar: 'Top HCPs by TRx',
      line: 'Trend Over Time',
      pie: 'Market Share Breakdown',
      scatter: 'Relationship Analysis',
    };
    return kindLabels[chart.kind] ?? 'Data Visualization';
  }
  return raw;
}

interface QueryResultChartProps {
  chart?: ChartPayload;
  chartRecommendation?: ChartRecommendation;
  dataTable?: Record<string, unknown>[] | null;
}

export const QueryResultChart: React.FC<QueryResultChartProps> = ({
  chart,
  chartRecommendation,
  dataTable,
}) => {
  // Determine which chart payload to render
  const resolvedChart = useMemo((): ChartPayload | null => {
    const stackedWide = dataTable ? tableSupportsStackedBars(dataTable) : false;
    const recIsLine = chartRecommendation?.chart_type === 'line';
    let payload: ChartPayload | null = null;
    // Prefer backend bar payload when rows support stacking — avoids the LLM's single-y chart_rec
    // collapsing multi-series payer data into one arbitrary metric.
    const isHcpRanking = dataTable && dataTable.length > 0 && 
      ('hcp_name' in dataTable[0] || 'hco_name' in dataTable[0] || 'payer' in dataTable[0] || 'name' in dataTable[0] || 'label' in dataTable[0]);
    const isBreakdownQuery = (chart?.title || '').toLowerCase().match(/mix|breakdown|share|split|break\s*out/);
    const skipStackingForRanking = isHcpRanking && !isBreakdownQuery;

    if (
      stackedWide &&
      !recIsLine &&
      !skipStackingForRanking &&
      chart?.kind === 'bar' &&
      Array.isArray(chart.data) &&
      chart.data.length >= 1
    ) {
      payload = chart;
    } else if (chartRecommendation && dataTable) {
      payload = chartRecToPayload(chartRecommendation, dataTable);
    } else if (chart && Array.isArray(chart.data)) {
      if (chart.kind === 'bar' && chart.data.length >= 1) {
        payload = chart;
      } else if (chart.data.length > 1) {
        payload = chart;
      }
    }

    if (
      !payload &&
      stackedWide &&
      !recIsLine &&
      !skipStackingForRanking &&
      dataTable &&
      dataTable.length > 1
    ) {
      const lk = pickStableBarLabelColumnKey(dataTable);
      const mk = findStackableMetricKeys(dataTable, lk);
      if (mk.length >= 2) {
        payload = {
          kind: 'bar',
          data: dataTable.map((r) => ({
            name: String(r[lk] ?? ''),
            value: num(r[mk[0]]),
          })),
          title: 'Breakdown (stacked)',
          description: '',
          yAxisLabel: formatYAxisLabel(mk[0]),
        };
      }
    }

    if (
      !payload &&
      isHcpRanking &&
      dataTable &&
      dataTable.length >= 1
    ) {
      const lk = pickStableBarLabelColumnKey(dataTable);
      // Find the best single metric to show as a combined bar
      const totalKey = Object.keys(dataTable[0]).find(k => looksLikeTotalKey(k)) || 
                       findStackableMetricKeys(dataTable, lk)[0] || 
                       Object.keys(dataTable[0]).find(k => looksLikeMetricKey(k));
      
      if (totalKey) {
        payload = {
          kind: 'bar',
          data: dataTable
            .map((r) => ({
              label: String(r[lk] ?? ''),
              value: num(r[totalKey]),
            }))
            .sort((a, b) => b.value - a.value),
          title: chart?.title || `Top ${dataTable.length} HCPs by ${titleCaseFromKey(totalKey)}`,
          description: '',
          yAxisLabel: formatYAxisLabel(totalKey),
        };
      }
    }

    if (!payload) return null;

    let yLabel = payload.yAxisLabel;
    let sourceData = dataTable && dataTable.length > 0 ? dataTable : payload.data;
    
    // Create a shallow copy to avoid mutating React props
    const nextPayload = { ...payload };
    if (nextPayload.kind === 'line') {
      nextPayload.data = norm(nextPayload.data)
        .map((row) => ({ name: formatMonthLabel(row.label), value: row.value }))
        .sort((a, b) => (parseMonthTime(a.name) ?? 0) - (parseMonthTime(b.name) ?? 0));
    }

    // CHART DISPLAY CAP — always show at most 10 bars for readability.
    // The full dataset remains in dataTable (used for CSV download).
    const CHART_BAR_CAP = 10;
    if (nextPayload.kind === 'bar' || nextPayload.kind === 'pie') {
      // Ensure descending sort by value before slicing to the display cap.
      nextPayload.data = [...nextPayload.data].sort((a, b) => num(b.value) - num(a.value));
      
      nextPayload.data = nextPayload.data.slice(0, CHART_BAR_CAP);
      sourceData = sourceData.slice(0, CHART_BAR_CAP);
    }

    let metricColumn: string | undefined;
    if (sourceData && sourceData.length > 0) {
      const keys = Object.keys(sourceData[0]);
      const ignoreList = ['hcp_name','city','state','primary_specialty', 'secondary_specialty', 'hco_name', 'npi_id','region','area', 'q1_26_target_flag', 'q1_26_decile', 'name', 'value'];
      
      metricColumn = keys.find(k => looksLikeMetricKey(k) && !ignoreList.includes(k.toLowerCase()));
      
      if (!metricColumn) {
        // Fallback: just find any column that isn't name/value
        metricColumn = keys.find(k => !['name', 'value', 'hcp_name'].includes(k.toLowerCase()));
      }
    }
    
    // Do not relabel multi-series tables as a single-metric "Top N by X" bar.
    if (stackedWide && nextPayload.kind === 'bar' && sourceData && sourceData.length > 0) {
      const lk = pickStableBarLabelColumnKey(sourceData);
      const multi = findStackableMetricKeys(sourceData, lk);
      if (multi.length >= 2) {
        metricColumn = undefined;
        const allShare = multi.every((k) => looksLikePercentageColumn(k));
        const metricLabel = allShare ? 'Payer Share (%)' : 'TRx Volume';
        // Always set a meaningful title for stacked charts
        nextPayload.title = `Top ${sourceData.length} HCPs by ${metricLabel}`;
        yLabel = allShare ? 'Share (%)' : 'TRx / volume';
      }
    }

    if (metricColumn) {
      const formattedMetric = metricColumn
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());
      
      // Override Y axis label
      yLabel = formattedMetric;

      // Override title — chart is capped to CHART_BAR_CAP bars; rowCount reflects that
      const rowCount = sourceData.length; // already sliced to cap above
      const hasHcp = sourceData[0] && 'hcp_name' in sourceData[0];
      if (hasHcp) {
        nextPayload.title = `Top ${rowCount} HCPs by ${formattedMetric}`;
      } else if (nextPayload.kind === 'pie' || nextPayload.kind === 'line') {
        // For pie/line let the existing chart title (from backend) pass through;
        // titleOf() will clean it if it looks like a query string.
      } else {
        nextPayload.title = `Top ${rowCount} by ${formattedMetric}`;
      }

      // Fix 3: Replace "Value" in description/caption with actual metric name
      if (nextPayload.description) {
        nextPayload.description = nextPayload.description.replace(/\bValue\b/g, formattedMetric);
      }
    } else if (!yLabel) {
      yLabel = 'Value';
    }

    return { ...nextPayload, yAxisLabel: yLabel };
  }, [chart, chartRecommendation, dataTable]);


  const data = useMemo(
    () => (resolvedChart ? norm(resolvedChart.data) : []),
    [resolvedChart],
  );
  const canvasRef = useRef<ChartJS<'bar' | 'line' | 'doughnut' | 'scatter'> | null>(null);

  const minPts =
    resolvedChart?.kind === 'bar' || resolvedChart?.kind === 'pie'
      ? 1
      : 2;
  if (!resolvedChart || data.length < minPts) return null;

  const exportPng = () => {
    const c = canvasRef.current;
    if (!c) return;
    const a = document.createElement('a');
    a.href = c.toBase64Image('image/png', 1);
    a.download = `${titleOf(resolvedChart).replace(/\s+/g, '_').toLowerCase()}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  /** Shared chart wrapper styling. */
  const wrapClass = 'mt-4 rounded-xl border border-gray-200 bg-white p-4';
  const vals = data.map((x) => x.value);
  const yMin = vals.length > 0 ? Math.min(...vals) : 0;
  let yMax = vals.length > 0 ? Math.max(...vals) : 100;
  
  // If all values are 0, set a small positive max so the scale isn't collapsed
  if (yMax <= 0) {
    yMax = 100; 
  }

  const yRange = yMax - yMin;
  const yMinPadded = Math.max(0, yMin - yRange * 0.1);
  const yMaxPadded = yMax + yRange * 0.1;
  const maxVal = vals.length > 0 ? Math.max(...vals) : 0;
  const minVal = vals.length > 0 ? Math.min(...vals) : 0;
  // If the fluctuation is less than 15% of the maximum value, zoom the Y-axis by not starting at zero.
  const shouldBeginAtZero = maxVal === 0 || (maxVal - minVal) / maxVal > 0.15;

  const exportBtn = (
    <button
      type="button"
      onClick={exportPng}
      className="mt-3 rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-xs font-semibold text-gray-700 hover:bg-gray-50 transition-colors"
    >
      Export Chart
    </button>
  );

  if (resolvedChart.kind === 'bar') {
    // Cap the chart source rows to top 10 — full dataset is still in dataTable for CSV.
    const CHART_ROW_CAP = 10;
    
    // Sort before slicing to ensure we show the true Top 10
    const sortedForChart = dataTable ? [...dataTable].sort((a, b) => {
      const lk = pickStableBarLabelColumnKey(dataTable);
      const metrics = findStackableMetricKeys(dataTable, lk);
      if (metrics.length >= 1) {
        const sumA = metrics.reduce((s, m) => s + num(a[m]), 0);
        const sumB = metrics.reduce((s, m) => s + num(b[m]), 0);
        return sumB - sumA;
      }
      // Fallback to name/value if no other metrics found
      return num(b.value) - num(a.value);
    }) : [];

    const stackedSourceRows =
      sortedForChart.length > 0
        ? sortedForChart.slice(0, CHART_ROW_CAP)
        : (resolvedChart.data as Record<string, unknown>[]).slice(0, CHART_ROW_CAP);
    const stacked = resolveStackedBarData(stackedSourceRows, resolvedChart, chartRecommendation);
    const isStacked = !!stacked;
    const stackedXTitle =
      isStacked && stackedSourceRows[0] && 'hcp_name' in stackedSourceRows[0]
        ? 'HCP'
        : isStacked
          ? titleCaseFromKey(pickStableBarLabelColumnKey(stackedSourceRows))
          : (resolvedChart.description || 'Category');
    const stackedYTitle = isStacked
      ? stacked?.yAxisSuggested || resolvedChart.yAxisLabel || 'Value'
      : resolvedChart.yAxisLabel || 'Value';
    const barColors = data.map((_, idx) => PALETTE[idx % PALETTE.length]);
    const d = isStacked
      ? {
          labels: (stacked?.labels ?? []).map((x) => x.length > 12 ? x.substring(0, 12) + '...' : x),
          datasets: (stacked?.datasets ?? []).map((ds) => ({
            ...ds,
            borderRadius: 4,
            borderSkipped: false as const,
          })),
        }
      : {
          labels: data.map((x) => {
            const l = String(x.label || '').trim();
            return l.length > 12 ? l.substring(0, 12) + '...' : l;
          }),
          datasets: [
            {
              label: resolvedChart.yAxisLabel || resolvedChart.title || 'Value',
              data: data.map((x) => x.value),
              backgroundColor: barColors,
              borderRadius: 6,
              borderSkipped: false,
            },
          ],
        };
    return (
      <div className={wrapClass}>
        <h3 className="mb-3 text-base font-semibold text-[#0b5fa5]">{titleOf(resolvedChart, stacked ?? null)}</h3>
        <div style={{ minHeight: 300, width: '100%' }}>
          <Bar
            ref={canvasRef as never}
            data={d}
            options={{
              responsive: true,
              maintainAspectRatio: false,
              plugins: {
                legend: { 
                  display: isStacked ? (stacked?.datasets ?? []).length > 1 : false, 
                  position: 'bottom' 
                },
                tooltip: { 
                  callbacks: { 
                    title: (ctx) =>
                      isStacked
                        ? String(stacked?.labels?.[ctx[0].dataIndex] ?? ctx[0].label ?? '')
                        : (data[ctx[0].dataIndex]?.label ?? String(ctx[0].label ?? '')),
                    label: (ctx) => ` ${(ctx.parsed.y ?? 0).toLocaleString()}`,
                  } 
                },
              },
              scales: {
                x: {
                  title: { display: true, text: stackedXTitle },
                  ticks: { maxRotation: 45, minRotation: 45 },
                  stacked: isStacked,
                },
                y: {
                  title: { display: true, text: stackedYTitle },
                  beginAtZero: true,
                  ...(isStacked ? {} : (!shouldBeginAtZero ? { min: yMinPadded, max: yMaxPadded } : {})),
                  stacked: isStacked,
                },
              },
            }}
          />
        </div>
        {exportBtn}
      </div>
    );
  }

  if (resolvedChart.kind === 'line') {
    const d = {
      labels: data.map((x) => formatMonthLabel(x.label)),
      datasets: [
        {
          label: resolvedChart.yAxisLabel || resolvedChart.title || 'Value',
          data: data.map((x) => x.value),
          borderColor: PALETTE[0],
          backgroundColor: hexToRgba(PALETTE[0], 0.15),
          tension: 0.4,
          pointRadius: 5,
          pointHoverRadius: 7,
          fill: true,
        },
      ],
    };
    return (
      <div className={wrapClass}>
        <h3 className="mb-3 text-base font-semibold text-[#0b5fa5]">{titleOf(resolvedChart)}</h3>
        <div style={{ minHeight: 300, width: '100%' }}>
          <Line
            ref={canvasRef as never}
            data={d}
            options={{
              responsive: true,
              maintainAspectRatio: false,
              plugins: {
                legend: { display: true, position: 'top' },
                tooltip: { 
                  callbacks: { 
                    title: (ctx) => data[ctx[0].dataIndex].label,
                    label: (ctx) => ` ${(ctx.parsed.y ?? 0).toLocaleString()}` 
                  } 
                },
              },
              scales: {
                x: { 
                  type: 'category',
                  title: { display: true, text: 'Time' },
                  ticks: { maxRotation: 45, minRotation: 45 }
                },
                y: {
                  type: 'linear',
                  title: { display: true, text: resolvedChart.yAxisLabel || 'Value' },
                  beginAtZero: shouldBeginAtZero,
                  ...(shouldBeginAtZero
                    ? {}
                    : { min: yMinPadded, max: yMaxPadded }),
                },
              },
            }}
          />
        </div>
        {exportBtn}
      </div>
    );
  }

  if (resolvedChart.kind === 'scatter') {
    const pts = data.map((x, i) => ({ x: i + 1, y: x.value, _l: x.label }));
    return (
      <div className={wrapClass}>
        <h3 className="mb-3 text-base font-semibold text-[#0b5fa5]">{titleOf(resolvedChart)}</h3>
        <div style={{ minHeight: 300, width: '100%' }}>
          <Scatter
            ref={canvasRef as never}
            data={{ datasets: [{ label: 'Data', data: pts, backgroundColor: PALETTE[0], pointRadius: 6 }] }}
            options={{
              responsive: true,
              maintainAspectRatio: false,
              plugins: {
                tooltip: {
                  callbacks: {
                    label: (ctx) => `${pts[ctx.dataIndex]?._l ?? 'Point'}: ${(ctx.parsed.y ?? 0).toLocaleString()}`,
                  },
                },
              },
              scales: {
                x: { title: { display: true, text: resolvedChart.description || 'Index' } },
                y: {
                  title: { display: true, text: resolvedChart.yAxisLabel || 'Value' },
                  beginAtZero: shouldBeginAtZero,
                  ...(shouldBeginAtZero
                    ? {}
                    : { min: yMinPadded, max: yMaxPadded }),
                },
              },
            }}
          />
        </div>
        {exportBtn}
      </div>
    );
  }

  // Default: pie rendered as donut
  const total = data.reduce((s, x) => s + x.value, 0) || 1;
  const pieSlices = data.slice(0, 6);
  const d = {
    labels: pieSlices.map((x) => x.label),
    datasets: [
      {
        data: pieSlices.map((x) => x.value),
        // Slice palette to exactly the number of data points so Chart.js
        // doesn't generate phantom legend entries for unused colors.
        backgroundColor: PALETTE.slice(0, pieSlices.length),
        borderWidth: 2,
        borderColor: '#fff',
      },
    ],
  };
  return (
    <div className={wrapClass}>
      <h3 className="mb-3 text-base font-semibold text-[#0b5fa5]">{titleOf(resolvedChart)}</h3>
      <div style={{ minHeight: 300, width: '100%' }}>
        <Doughnut
          ref={canvasRef as never}
          data={d}
          options={{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
              legend: { position: 'bottom', labels: { padding: 12 } },
              tooltip: {
                callbacks: {
                  label: (ctx) => {
                    const v = num(ctx.parsed);
                    const pct = ((v / total) * 100).toFixed(1);
                    return ` ${ctx.label}: ${v.toLocaleString()} TRx (${pct}% of total)`;
                  },
                },
              },
            },
          }}
        />
      </div>
      {exportBtn}
    </div>
  );
};
