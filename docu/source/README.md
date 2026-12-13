# Supplemental SEC submissions

[The original export](extra_sub.csv) contains 104 distinct accession numbers.
It uses semicolons, a UTF-8 byte order mark and multiline date fields. The
[packaged CSV](../../src/edgarfacts/extract/extra_sub.csv) has one line per
accession with ISO dates, second-resolution timestamps and complete numeric
fields. Only the packaged file is read during extraction.

## How the rows were reconciled

1. Match each accession (`adsh`) to the filename in the
   [SEC quarterly master index](https://www.sec.gov/Archives/edgar/full-index/)
   for the acceptance quarter. Pad to 18 digits and format as
   `0000000000-00-000000`. The accession prefix can identify a filing agent.
   Use the issuer CIK from the index. For joint filings, use the listed parent
   company. This filled 59 missing CIKs and corrected HP's CIK to 47217.
2. Use the same [SEC ticker mapping](https://www.sec.gov/include/ticker.txt)
   as the pipeline. The 59 records without CIKs had conflicting symbols.
   For example, [Box](https://www.sec.gov/Archives/edgar/data/1372612/000156459016024983/0001564590-16-024983-index.htm)
   and [Ambarella](https://www.sec.gov/Archives/edgar/data/1280263/000156459016025032/0001564590-16-025032-index.htm)
   were both labeled `saic`.
3. Use filing detail pages for missing or conflicting SICs and the filing's
   XBRL schema imports for missing US GAAP taxonomy years. Preserve the
   original period and acceptance timestamps. Keep the SEC amendment suffix
   on forms and map transition reports `10-QT` and `10-KT` to the supported
   `10-Q` and `10-K` forms.
4. Compute amendment links across the combined submissions by CIK, period
   and acceptance time. The two rows originally linked under `qumu` belong
   to different issuers, Newmont and Chevron.

When adding records, keep each accession unique. The pipeline skips packaged
rows when that accession is already in the extracted or historical submissions.
