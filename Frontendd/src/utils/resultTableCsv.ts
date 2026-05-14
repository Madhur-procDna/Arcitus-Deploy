/** Arcutis HCP TRx export template — column order labels match business CSV / Excel conventions. */
const HCP_TRX_CSV_COLUMNS = [
  'rank',
  'npi_id',
  'hcp_name',
  'city',
  'state',
  'primary_specialty',
  'hco_name',
  'zoryve_trx',
  'other_bns',
  'all_brand_trx',
] as const;

const OTHER_BNST_ALIASES = [
  'other_bns',
  'other_bnst_incl_tcs_trx',
  'other_bnst_trx',
  'other_bnst_named_col_trx',
] as const;

function ciKeyLookup(row: Record<string, unknown>, key: string): unknown {
  const found = Object.keys(row).find((k) => k.toLowerCase() === key.toLowerCase());
  return found !== undefined ? row[found] : undefined;
}

/**
 * When rows look like an HCP TRx leaderboard (npi + hco + brand totals),
 * coerce to canonical column names/order for CSV download — including
 * renaming long Other-BNST aliases to ``other_bns``.
 */
export function normalizeHcpTrxTableForCsv(
  columns: string[],
  rows: Record<string, unknown>[],
): { columns: string[]; rows: Record<string, unknown>[] } {
  if (!rows.length) return { columns, rows };
  const lower = columns.map((c) => c.toLowerCase());
  const hasShape =
    lower.includes('npi_id') &&
    lower.includes('hcp_name') &&
    (lower.includes('all_brand_trx') || lower.includes('zoryve_trx'));
  if (!hasShape) return { columns, rows };

  let otherBnSource: string | undefined;
  for (const alias of OTHER_BNST_ALIASES) {
    const idx = lower.indexOf(alias.toLowerCase());
    if (idx >= 0) {
      otherBnSource = columns[idx];
      break;
    }
  }

  const outRows = rows.map((row, idx) => {
    const existingRank = ciKeyLookup(row, 'rank');
    let rank: number =
      typeof existingRank === 'number' && Number.isFinite(existingRank)
        ? existingRank
        : Number(existingRank);
    if (!Number.isFinite(rank) || rank <= 0) rank = idx + 1;

    let otherBn: unknown =
      ciKeyLookup(row, 'other_bns') ??
      (otherBnSource ? row[otherBnSource] : undefined);
    if (otherBn === undefined || otherBn === null || otherBn === '') {
      for (const alias of OTHER_BNST_ALIASES) {
        const v = ciKeyLookup(row, alias);
        if (v !== undefined && v !== null && v !== '') {
          otherBn = v;
          break;
        }
      }
    }

    const out: Record<string, unknown> = {
      rank,
      npi_id: ciKeyLookup(row, 'npi_id') ?? '',
      hcp_name: ciKeyLookup(row, 'hcp_name') ?? '',
      city: ciKeyLookup(row, 'city') ?? '',
      state: ciKeyLookup(row, 'state') ?? '',
      primary_specialty: ciKeyLookup(row, 'primary_specialty') ?? '',
      hco_name: ciKeyLookup(row, 'hco_name') ?? '',
      zoryve_trx: ciKeyLookup(row, 'zoryve_trx') ?? '',
      other_bns: otherBn ?? '',
      all_brand_trx: ciKeyLookup(row, 'all_brand_trx') ?? '',
    };
    return out;
  });

  return { columns: [...HCP_TRX_CSV_COLUMNS], rows: outRows };
}

export function escapeCsvCell(v: unknown): string {
  let s = v === null || v === undefined ? '' : String(v);
  // Prevent Excel scientific notation / coercion for typical NPI lengths
  if (/^\d{9,10}$/.test(s)) {
    s = `\t${s}`;
  }
  // Neutralize spreadsheet formula injection when CSV is opened in Excel/Sheets.
  if (/^[=\-+@]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function resultTableToCsv(columns: string[], rows: Record<string, unknown>[]): string {
  const { columns: colsIn, rows: rowsIn } = normalizeHcpTrxTableForCsv(columns, rows);
  const hasRankCol = colsIn.some((c) => /^rank$/i.test(String(c).trim()));
  const outCols = hasRankCol ? colsIn : ['rank', ...colsIn];
  const header = outCols.map(escapeCsvCell).join(',');
  const lines = rowsIn.map((row, idx) =>
    outCols
      .map((c) => {
        if (!hasRankCol && c === 'rank') return escapeCsvCell(idx + 1);
        return escapeCsvCell(row[c]);
      })
      .join(','),
  );
  return [header, ...lines].join('\r\n');
}

export function downloadResultTableCsv(columns: string[], rows: Record<string, unknown>[]): void {
  const csv = resultTableToCsv(columns, rows);
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  const d = new Date();
  const iso = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  a.download = `arcutis_data_${iso}.csv`;
  // Some environments ignore a bare `a.click()` unless the element is attached.
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // Revoke after the browser has a chance to start the download.
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
