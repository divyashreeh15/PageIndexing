PageIndexing — 10 Demo Questions (FinanceBench, Verified Correct)

Each of the following questions was:
  (1) drawn from the public FinanceBench benchmark (150 analyst-written questions)
  (2) retrieved correctly by our 4-channel system (correct page in top-5)
  (3) judged correct against the published ground-truth answer by an independent LLM judge

You can re-run any of these live in the web UI at http://localhost:8000.

================================================================================

DEMO QUESTION 1 — 3M
  Document         : 3M_2022_10K
  Question type    : domain-relevant
  FinanceBench ID  : financebench_id_01226

  Question         : What drove operating margin change as of FY2022 for 3M? If operating margin is not a useful metric for a company like this, then please state that and explain why.

  Ground-truth     : Operating Margin for 3M in FY2022 has decreased by 1.7% primarily due to: 
-Decrease in gross Margin
-mostly one-off charges including Combat Arms Earplugs litigation, impairment related to exiting PFAS manufacturing, costs related to exiting Russia and divestiture-related restructuring
charges
  Gold pages       : [27]

  Our answer       : Operating margin for 3M declined from 20.8% in FY2021 to 19.1% in FY2022, a decrease of 1.7 percentage points (page 20). The primary drivers of this decline were special items, which reduced operating margin by 1.7 percentage points in FY2022. These special items included: (1) net costs for signi...
  Retrieved top-5  : [21, 27, 24, 30, 31]
  Confidence       : high
  Latency          : 60.5 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 2 — Activision Blizzard
  Document         : ACTIVISIONBLIZZARD_2019_10K
  Question type    : metrics-generated
  FinanceBench ID  : financebench_id_07966

  Question         : What is the FY2017 - FY2019 3 year average of capex as a % of revenue for Activision Blizzard? Answer in units of percents and round to one decimal place. Calculate (or extract) the answer from the statement of income and the cash flow statement.

  Ground-truth     : 1.9%
  Gold pages       : [70, 73]

  Our answer       : To calculate the 3-year average of capex as a % of revenue for FY2017–FY2019:

Step 1: Extract capital expenditures (capex) for each year from the Cash Flow Statement on page 73.
- FY2017 capex = (155) million (negative value indicates cash outflow)
- FY2018 capex = (131) million
- FY2019 capex =...
  Retrieved top-5  : [70, 73, 37, 62, 32]
  Confidence       : high
  Latency          : 64.4 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 3 — Adobe
  Document         : ADOBE_2015_10K
  Question type    : metrics-generated
  FinanceBench ID  : financebench_id_04735

  Question         : You are an investment banker and your only resource(s) to answer the following question is (are): the statement of financial position and the cash flow statement. Here's the question: what is the FY2015 operating cash flow ratio for Adobe? Operating cash flow ratio is defined as: cash from operations / total current liabilities. Round your answer to two decimal places.

  Ground-truth     : 0.66
  Gold pages       : [59, 63]

  Our answer       : To calculate the FY2015 operating cash flow ratio for Adobe, defined as cash from operations divided by total current liabilities, we use the following figures from the provided documents:

- Cash from operations (Net cash provided by operating activities) for FY2015: $1,469,502,000 (from the Cas...
  Retrieved top-5  : [63, 59, 60, 61, 51]
  Confidence       : high
  Latency          : 1.7 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 4 — AES Corporation
  Document         : AES_2022_10K
  Question type    : domain-relevant
  FinanceBench ID  : financebench_id_01319

  Question         : What is the quantity of restructuring costs directly outlined in AES Corporation's income statements for FY2022? If restructuring costs are not explicitly outlined then state 0.

  Ground-truth     : 0
  Gold pages       : [132]

  Our answer       : The quantity of restructuring costs directly outlined in AES Corporation's income statements for FY2022 is 0. Restructuring costs are not explicitly listed as a line item in the income statement on page 132. Furthermore, the document on page 95 states that 'There were no such costs in 2020, 2021 ...
  Retrieved top-5  : [132, 135, 134, 166, 167]
  Confidence       : high
  Latency          : 4.9 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 5 — Amazon
  Document         : AMAZON_2017_10K
  Question type    : metrics-generated
  FinanceBench ID  : financebench_id_06655

  Question         : What is Amazon's FY2017 days payable outstanding (DPO)? DPO is defined as: 365 * (average accounts payable between FY2016 and FY2017) / (FY2017 COGS + change in inventory between FY2016 and FY2017). Round your answer to two decimal places. Address the question by using the line items and information shown within the balance sheet and the P&L statement.

  Ground-truth     : 93.86
  Gold pages       : [38, 40]

  Our answer       : To calculate Amazon's FY2017 days payable outstanding (DPO), we use the formula: 

DPO = 365 * (average accounts payable between FY2016 and FY2017) / (FY2017 COGS + change in inventory between FY2016 and FY2017).

Step 1: Find accounts payable for FY2016 and FY2017.
- Accounts payable (FY2016): $...
  Retrieved top-5  : [40, 38, 44, 37, 43]
  Confidence       : high
  Latency          : 25.1 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 6 — Amcor
  Document         : AMCOR_2023_10K
  Question type    : domain-relevant
  FinanceBench ID  : financebench_id_01148

  Question         : What industry does AMCOR primarily operate in?

  Ground-truth     : Amcor is a global leader in packaging production for various use cases.
  Gold pages       : [5]

  Our answer       : AMCOR primarily operates in the packaging industry, specifically focused on developing and producing responsible packaging for food, beverage, pharmaceutical, medical, home and personal-care, and other products. This is explicitly stated on page 5, which describes Amcor as "a global leader in dev...
  Retrieved top-5  : [5, 7, 6, 15, 9]
  Confidence       : high
  Latency          : 54.5 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 7 — AMD
  Document         : AMD_2022_10K
  Question type    : novel-generated
  FinanceBench ID  : financebench_id_00563

  Question         : From FY21 to FY22, excluding Embedded, in which AMD reporting segment did sales proportionally increase the most?

  Ground-truth     : Data Center
  Gold pages       : [48]

  Our answer       : To determine which AMD reporting segment, excluding Embedded, had the highest proportional sales increase from FY21 to FY22, we analyze the net revenue by segment from the financial tables. The relevant data is found on page 48 and page 68, which report segment net revenue for FY22 and FY21.

Fro...
  Retrieved top-5  : [68, 48, 54, 43, 50]
  Confidence       : high
  Latency          : 59.5 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 8 — American Express
  Document         : AMERICANEXPRESS_2022_10K
  Question type    : domain-relevant
  FinanceBench ID  : financebench_id_01351

  Question         : How much has the effective tax rate of American Express changed between FY2021 and FY2022?

  Ground-truth     : The effective tax rate for American Express has changed/dropped from 24.6% in FY 2021 to 21.6% in FY 2022.
  Gold pages       : [44]

  Our answer       : The effective tax rate for American Express was 21.6% in FY2022 and 24.6% in FY2021, as reported in the Selected Metrics and Ratios section of the financial statements on page 44. The change in the effective tax rate between FY2021 and FY2022 is a decrease of 3.0 percentage points (24.6% - 21.6% ...
  Retrieved top-5  : [146, 148, 122, 147, 44]
  Confidence       : high
  Latency          : 64.5 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 9 — American Water Works
  Document         : AMERICANWATERWORKS_2021_10K
  Question type    : metrics-generated
  FinanceBench ID  : financebench_id_04254

  Question         : Basing your judgments off of the cash flow statement and the income statement, what is American Water Works's FY2021 unadjusted operating income + depreciation and amortization from the cash flow statement (unadjusted EBITDA) in USD millions?

  Ground-truth     : $1832.00
  Gold pages       : [86, 88]

  Our answer       : American Water Works's FY2021 unadjusted operating income is $1,196 million, as reported on page 86 and page 63 in the income statement under 'Operating income' for the year ended December 31, 2021. The FY2021 depreciation and amortization amount is $636 million, listed in the cash flow statement...
  Retrieved top-5  : [88, 86, 84, 55, 63]
  Confidence       : high
  Latency          : 56.2 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------

DEMO QUESTION 10 — Best Buy
  Document         : BESTBUY_2017_10K
  Question type    : metrics-generated
  FinanceBench ID  : financebench_id_02608

  Question         : In agreement with the information outlined in the income statement, what is the FY2015 - FY2017 3 year average net profit margin (as a %) for Best Buy? Answer in units of percents and round to one decimal place.

  Ground-truth     : 2.8%
  Gold pages       : [56]

  Our answer       : To calculate the 3-year average net profit margin for Best Buy from FY2015 to FY2017, we use the net earnings including noncontrolling interests and revenue figures from the income statement data provided.

From page 26 (Item 6. Selected Financial Data):
- FY2015 Revenue = $40,339 million
- FY201...
  Retrieved top-5  : [56, 31, 26, 58, 57]
  Confidence       : high
  Latency          : 57.1 s
  Verdict          : CORRECT (LLM-judged)

--------------------------------------------------------------------------------
