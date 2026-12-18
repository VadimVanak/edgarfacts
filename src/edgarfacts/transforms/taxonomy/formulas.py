"""Build statement tags and formula ranges from US GAAP taxonomy arcs."""

from __future__ import annotations

import re
from collections import Counter, deque
from math import gcd

import numpy as np
import pandas as pd

from .reader import read_taxonomy_arcs_many


def _statement_definitions() -> dict[str, str]:
    statements = {}

    statements["IS"] = """NetIncomeLossAvailableToCommonStockholdersBasic
- NetIncomeLoss
  - ProfitLoss
    - IncomeLossFromContinuingOperationsIncludingPortionAttributableToNoncontrollingInterest
      - IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest
        - IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments
          - OperatingIncomeLoss
            - GrossProfit
              - Revenues
              - CostOfRevenue            
            - OperatingExpenses
              - ResearchAndDevelopmentExpense
              - DepreciationAndAmortization
              - AmortizationOfIntangibleAssets
              - SellingGeneralAndAdministrativeExpense
                - GeneralAndAdministrativeExpense
                - SellingAndMarketingExpense
              - ProvisionForDoubtfulAccounts
          - NonoperatingIncomeExpense
            - OtherNonoperatingIncomeExpense
          - InterestAndDebtExpense
            - InterestExpense
            - InterestExpenseNonoperating
            - GainsLossesOnExtinguishmentOfDebt
        - IncomeLossFromEquityMethodInvestments 
      - IncomeTaxExpenseBenefit
    - IncomeLossFromDiscontinuedOperationsNetOfTax
  - NetIncomeLossAttributableToNoncontrollingInterest
- PreferredStockDividendsAndOtherAdjustments"""

    statements["BS"] = """Assets
- AssetsCurrent
  - CashCashEquivalentsAndShortTermInvestments
    - CashAndCashEquivalentsAtCarryingValue
    - ShortTermInvestments
    - RestrictedCashAndInvestmentsCurrent
  - ReceivablesNetCurrent
  - InventoryNet
  - PrepaidExpenseCurrent
  - OtherAssetsCurrent
- AssetsNoncurrent
  - OperatingLeaseRightOfUseAsset
  - PropertyPlantAndEquipmentNet
    - PropertyPlantAndEquipmentGross
    - AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment
  - EquityMethodInvestments
  - IntangibleAssetsNetIncludingGoodwill
    - Goodwill
    - IntangibleAssetsNetExcludingGoodwill
  - DeferredIncomeTaxAssetsNet
  - OtherAssetsNoncurrent
LiabilitiesAndStockholdersEquity
- Liabilities
  - LiabilitiesCurrent
    - AccountsPayableAndAccruedLiabilitiesCurrent
      - AccountsPayableCurrent
      - AccruedLiabilitiesCurrent
        - OtherAccruedLiabilitiesCurrent
        - EmployeeRelatedLiabilitiesCurrent
        - TaxesPayableCurrent
        - InterestPayableCurrent
      - DeferredRevenueCurrent
      - DebtCurrent
        - ShortTermBorrowings
        - LongTermDebtAndCapitalLeaseObligationsCurrent
          - LongTermDebtCurrent
        - OtherLiabilitiesCurrent
      - LiabilitiesNoncurrent
        - LongTermDebtAndCapitalLeaseObligations
          - LongTermDebtNoncurrent
          - FinanceLeaseLiabilityNoncurrent
        - LiabilitiesOtherThanLongtermDebtNoncurrent
          - DeferredRevenueNoncurrent
          - DeferredIncomeTaxLiabilitiesNet
          - OtherLiabilitiesNoncurrent
          - OperatingLeaseLiabilityNoncurrent
- StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest
  - StockholdersEquity
    - PreferredStockValue
    - CommonStockValue
    - TreasuryStockValue
    - AdditionalPaidInCapital
      - AdditionalPaidInCapitalCommonStock
    - AccumulatedOtherComprehensiveIncomeLossNetOfTax
    - RetainedEarningsAccumulatedDeficit
  - MinorityInterest"""

    statements["CF"] = """NetCashProvidedByUsedInOperatingActivities
- NetCashProvidedByUsedInOperatingActivitiesContinuingOperations
  - ProfitLoss
  - AdjustmentsToReconcileNetIncomeLossToCashProvidedByUsedInOperatingActivities
    - AdjustmentsNoncashItemsToReconcileNetIncomeLossToCashProvidedByUsedInOperatingActivities
      - DepreciationDepletionAndAmortization
        - Depreciation
        - AdjustmentForAmortization
          - AmortizationOfIntangibleAssets
          - AmortizationOfFinancingCostsAndDiscounts
      - ProvisionForDoubtfulAccounts
      - InventoryWriteDown
      - ShareBasedCompensation
      - GainLossOnDispositionOfAssets1
        - GainLossOnSaleOfPropertyPlantEquipment
      - GainLossOnInvestments
      - GainsLossesOnExtinguishmentOfDebt
      - DeferredIncomeTaxesAndTaxCredits
      - OtherNoncashIncomeExpense
    - IncreaseDecreaseInOperatingCapital
      - IncreaseDecreaseInOperatingAssets
        - IncreaseDecreaseInReceivables
        - IncreaseDecreaseInInventories
        - IncreaseDecreaseInPrepaidDeferredExpenseAndOtherAssets
        - IncreaseDecreaseInOtherOperatingAssets
      - IncreaseDecreaseInOperatingLiabilities
        - IncreaseDecreaseInContractWithCustomerLiability
        - IncreaseDecreaseInDeferredRevenue
        - IncreaseDecreaseInAccountsPayableAndAccruedLiabilities
          - IncreaseDecreaseInAccountsPayable
          - IncreaseDecreaseInAccruedLiabilities
          - IncreaseDecreaseInOtherAccountsPayableAndAccruedLiabilities
        - IncreaseDecreaseInOtherOperatingLiabilities
      - IncreaseDecreaseInOtherOperatingCapitalNet
- CashProvidedByUsedInOperatingActivitiesDiscontinuedOperations
NetCashProvidedByUsedInInvestingActivities
- NetCashProvidedByUsedInInvestingActivitiesContinuingOperations
  - PaymentsForProceedsFromProductiveAssets
    - PaymentsToAcquireProductiveAssets
      - PaymentsToAcquirePropertyPlantAndEquipment
      - PaymentsToAcquireIntangibleAssets
    - ProceedsFromSaleOfProductiveAssets
      - ProceedsFromSaleOfPropertyPlantAndEquipment
  - PaymentsForProceedsFromInvestments
    - PaymentsToAcquireInvestments
    - ProceedsFromSaleMaturityAndCollectionsOfInvestments
  - PaymentsForProceedsFromOtherInvestingActivities
- CashProvidedByUsedInInvestingActivitiesDiscontinuedOperations
NetCashProvidedByUsedInFinancingActivities
- NetCashProvidedByUsedInFinancingActivitiesContinuingOperations
  - ProceedsFromIssuanceOfLongTermDebt
  - ProceedsFromIssuanceOfCommonStock
  - ProceedsFromStockOptionsExercised
  - PaymentsForRepurchaseOfCommonStock
  - PaymentsOfDividends
    - PaymentsOfDividendsCommonStock
  - PaymentsRelatedToTaxWithholdingForShareBasedCompensation
  - ProceedsFromPaymentsForOtherFinancingActivities
- CashProvidedByUsedInFinancingActivitiesDiscontinuedOperations
CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect
EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsIncludingDisposalGroupAndDiscontinuedOperations
CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect"""
    return statements


def _select_relevant_arcs(
    arcs1: pd.DataFrame,
    rt_df: pd.DataFrame,
) -> pd.DataFrame:
    """Select equations touching target tags and their recursive dependencies."""
    equation_columns = ["version", "statement", "from"]
    target_tags = set(rt_df["tag"].dropna())

    seed_mask = arcs1["from"].isin(target_tags) | arcs1["to"].isin(target_tags)
    seed_keys = (
        arcs1.loc[seed_mask, equation_columns]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    # Map each equation to all of its right-hand-side tags.
    terms_by_equation = (
        arcs1.groupby(equation_columns, sort=False)["to"]
        .agg(list)
        .to_dict()
    )

    selected = set(seed_keys)
    pending = deque(selected)

    while pending:
        version, statement, lhs = pending.popleft()

        for rhs in terms_by_equation[(version, statement, lhs)]:
            dependency = (version, statement, rhs)
            if dependency in terms_by_equation and dependency not in selected:
                selected.add(dependency)
                pending.append(dependency)

    row_keys = pd.MultiIndex.from_frame(arcs1[equation_columns])
    return arcs1.loc[row_keys.isin(list(selected))].copy()


def _summarize_arc_formulas(arcs: pd.DataFrame) -> pd.DataFrame:
    equation_key = ["version", "statement", "seq", "from"]
    output_columns = ["version_from", "version_to", "formula"]
    formula_versions = set()

    for (version, _, _, lhs), rows in arcs.groupby(equation_key, sort=False):
        coefficients = Counter({lhs: 1})
        for tag, weight in rows[["to", "weight"]].itertuples(index=False, name=None):
            coefficients[tag] -= int(weight)

        terms = sorted(
            (tag, coefficient)
            for tag, coefficient in coefficients.items()
            if coefficient
        )
        if not terms:
            continue  # All terms cancel, leaving 0 = 0.

        # Normalize so equivalent rearrangements have identical coefficients.
        divisor = gcd(*(coefficient for _, coefficient in terms))
        if terms[0][1] < 0:
            divisor = -divisor

        parts = []
        for tag, coefficient in terms:
            coefficient //= divisor
            sign = "+" if coefficient > 0 else "-"
            magnitude = abs(coefficient)
            term = tag if magnitude == 1 else f"{magnitude}*{tag}"
            parts.append(f"{sign}{term}")

        formula_versions.add((version, "".join(parts).removeprefix("+")))

    by_version = pd.DataFrame.from_records(
        list(formula_versions), columns=["version", "formula"]
    )
    if by_version.empty:
        return pd.DataFrame(columns=output_columns)

    by_version = by_version.sort_values(["formula", "version"])
    previous_version = by_version.groupby("formula", sort=False)["version"].shift()

    consecutive = by_version["version"].sub(previous_version).eq(1)
    skips_2010 = previous_version.eq(2009) & by_version["version"].eq(2011)
    by_version["interval"] = (~(consecutive | skips_2010)).cumsum()

    return (
        by_version.groupby(["formula", "interval"], sort=False, as_index=False)
        .agg(version_from=("version", "min"), version_to=("version", "max"))
        .loc[:, output_columns]
        .sort_values(["version_from", "version_to", "formula"], ignore_index=True)
    )


def _compute_tag_depths(
    statements: dict[str, str],
    formula_ranges: pd.DataFrame,
    *,
    unanchored_depth: int = 2,
) -> dict[str, int]:
    """Read statement depths and infer depths for unlisted formula tags."""
    statement_line = re.compile(r"( *)(?:([-+]) +)?(\S+)")
    formula_term = re.compile(r"[+-](?:\d+\*)?([^+\-*\s]+)")

    if unanchored_depth < 1:
        raise ValueError("unanchored_depth must be at least 1.")

    statement_depths: dict[str, int] = {}

    for statement_name, statement in statements.items():
        for line_number, raw_line in enumerate(statement.splitlines(), start=1):
            line = raw_line.rstrip()
            if not line:
                continue

            match = statement_line.fullmatch(line)
            if match is None:
                raise ValueError(
                    f"Invalid line in {statement_name}, line {line_number}: "
                    f"{raw_line!r}"
                )

            indent, bullet, tag = match.groups()
            if bullet is None:
                if indent:
                    raise ValueError(
                        f"Indented tag without a bullet in {statement_name}, "
                        f"line {line_number}: {raw_line!r}"
                    )
                depth = 1
            else:
                if len(indent) % 2:
                    raise ValueError(
                        f"Expected two spaces per indentation level in "
                        f"{statement_name}, line {line_number}: {raw_line!r}"
                    )
                depth = 2 + len(indent) // 2

            statement_depths[tag] = max(depth, statement_depths.get(tag, 0))

    inferred_depths: dict[str, int] = {}

    for formula in formula_ranges["formula"].unique():
        if not isinstance(formula, str):
            raise ValueError(f"Invalid formula: {formula!r}")

        expression = formula if formula.startswith(("+", "-")) else "+" + formula
        terms = list(formula_term.finditer(expression))
        if not terms or "".join(term.group() for term in terms) != expression:
            raise ValueError(f"Invalid formula: {formula!r}")

        tags = {term.group(1) for term in terms}
        known_depths = [statement_depths[tag] for tag in tags if tag in statement_depths]
        inferred_depth = max(known_depths) + 1 if known_depths else unanchored_depth

        for tag in tags.difference(statement_depths):
            inferred_depths[tag] = max(inferred_depth, inferred_depths.get(tag, 0))

    return {**statement_depths, **inferred_depths}


def build_statement_formulas() -> tuple[np.ndarray, dict[str, int], pd.DataFrame]:
    """Download 2008–2025 taxonomy arcs (excluding 2010) and summarize formulas.

    Return statement tags in source order including duplicates, maximum depths
    by tag, and a DataFrame with version_from, version_to and formula columns.
    """
    arcs = read_taxonomy_arcs_many([2008, 2009, *range(2011, 2026)])
    statements = _statement_definitions()
    relevant_tags = np.array([
        line.replace("-", "").strip()
        for statement in statements.values()
        for line in statement.split("\n")
    ])
    relevant_arcs = _select_relevant_arcs(arcs, pd.DataFrame({"tag": relevant_tags}))
    formula_ranges = _summarize_arc_formulas(relevant_arcs)
    tag_depths = _compute_tag_depths(statements, formula_ranges)
    return relevant_tags, tag_depths, formula_ranges
