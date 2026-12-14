"""Generate the 32-document company corpus across 5 departments for Milestone 2.

Produces PDF, DOCX, TXT, and MD files in `company_docs/` along with
`company_docs/access_rules.json` (intentionally omitting
`unclassified_legacy_notes.txt` to verify fail-closed default permissions).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from fpdf import FPDF

DOCS_DIR = Path(__file__).resolve().parent / "company_docs"

ALL_ROLES = [
    "intern",
    "employee",
    "manager",
    "finance",
    "hr",
    "legal",
    "engineering",
    "executive",
]
INTERNAL_ROLES = [
    "employee",
    "manager",
    "finance",
    "hr",
    "legal",
    "engineering",
    "executive",
]


def _write_md_or_txt(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def _write_pdf(path: Path, title: str, sections: list[tuple[str, list[str]]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", style="B", size=15)
    pdf.multi_cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    for heading, paragraphs in sections:
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.multi_cell(0, 7, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        for line in paragraphs:
            if not line.strip():
                pdf.ln(2)
            else:
                pdf.multi_cell(0, 5.5, line, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    pdf.output(str(path))


def _write_docx(
    path: Path,
    title: str,
    sections: list[tuple[str, list[str]]],
    table_section: tuple[str, list[list[str]]] | None = None,
) -> None:
    doc = Document()
    doc.add_heading(title, level=1)

    for heading, paragraphs in sections:
        doc.add_heading(heading, level=2)
        for para in paragraphs:
            doc.add_paragraph(para)

    if table_section:
        t_heading, rows = table_section
        doc.add_heading(t_heading, level=2)
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        for r_idx, row in enumerate(rows):
            for c_idx, val in enumerate(row):
                table.rows[r_idx].cells[c_idx].text = val

    doc.save(str(path))


def generate_corpus(target_dir: Path = DOCS_DIR) -> tuple[int, Path]:
    """Create all 32 company documents and `access_rules.json`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    access_rules: dict[str, dict[str, Any]] = {}

    def register(
        filename: str,
        doc_id: str,
        title: str,
        department: str,
        sensitivity: str,
        allowed_roles: list[str],
    ) -> Path:
        access_rules[filename] = {
            "doc_id": doc_id,
            "title": title,
            "department": department,
            "sensitivity": sensitivity,
            "allowed_roles": allowed_roles,
        }
        return target_dir / filename

    # ------------------------------------------------------------------
    # 1. HR Department (8 docs)
    # ------------------------------------------------------------------
    _write_md_or_txt(
        register(
            "hr_travel_policy.md",
            "hr_travel_policy",
            "Travel and Expense Policy",
            "hr",
            "internal",
            INTERNAL_ROLES,
        ),
        """# Travel and Expense Policy

## Scope and Eligibility
This policy applies to all full-time employees, managers, and executives travelling on authorized company business. Interns require written VP pre-approval before booking travel.

## Booking and Flights
All domestic flights must be booked at least 14 days in advance using the corporate travel portal. Economy class is standard for flights under 6 hours; premium economy is permitted for international flights exceeding 6 hours.

## Lodging
Hotel stays are reimbursed up to $250 per night in standard cities and up to $340 per night in Tier-1 cities (New York, San Francisco, London, Tokyo).

## Meals
Employees can claim up to $75 per day for meals while travelling on company business. Alcohol is excluded from meal reimbursements unless part of an approved client dinner with manager sign-off.

## Per Diem Summary Table
| Category | Standard Limit | Tier-1 City Limit | Receipt Required |
| --- | --- | --- | --- |
| Daily Meals | $75 / day | $75 / day | Over $25 |
| Hotel Lodging | $250 / night | $340 / night | Always |
| Ground Transit | $80 / day | $110 / day | Always |
""",
    )

    _write_pdf(
        register(
            "hr_pto_and_leave.pdf",
            "hr_pto_and_leave",
            "PTO and Leave Policy",
            "hr",
            "internal",
            INTERNAL_ROLES,
        ),
        "PTO and Leave Policy",
        [
            (
                "Annual Paid Time Off",
                [
                    "Full-time employees accrue 20 days of Paid Time Off (PTO) per calendar year, accrued monthly.",
                    "Up to 5 unused PTO days may carry over into the next calendar year; excess days expire on December 31.",
                ],
            ),
            (
                "Sick and Wellness Leave",
                [
                    "Employees receive 10 paid sick and mental wellness days annually, separate from PTO.",
                    "A medical note is only required for absences exceeding 4 consecutive business days.",
                ],
            ),
            (
                "Parental Leave",
                [
                    "Primary and secondary caregivers receive 16 weeks of 100% paid parental leave within 12 months of birth or adoption.",
                ],
            ),
        ],
    )

    _write_md_or_txt(
        register(
            "hr_intern_onboarding.md",
            "hr_intern_onboarding",
            "Intern Onboarding Guide",
            "hr",
            "public",
            ALL_ROLES,
        ),
        """# Intern Onboarding Guide

## First Week Checklist
New interns pick up their security badge at the lobby reception desk on Monday at 9:30 AM and attend IT laptop provisioning at 10:30 AM.

## Mentorship and Schedule
Every intern is paired with a dedicated staff mentor and meets with them twice weekly. Standard core hours are 10:00 AM to 4:00 PM local time, with flexible start and end times.

## Intern Stipend and Perks
Interns receive a one-time $500 home-workspace setup stipend and complimentary commuter transit passes up to $150 per month.
""",
    )

    _write_md_or_txt(
        register(
            "hr_office_facilities.txt",
            "hr_office_facilities",
            "Office Facilities and Visitor Guide",
            "hr",
            "public",
            ALL_ROLES,
        ),
        """Office Facilities and Visitor Guide

# Building Access and Hours
San Francisco HQ (450 Market St) and New York Office (200 Hudson St) are open Monday through Friday from 7:30 AM to 8:00 PM. Badge access is required at all times.

# Guest Wi-Fi and Visitors
All visitors must be registered in Envoy 24 hours before arrival and escorted by an employee host. The guest wireless network is Northstar-Guest with daily rotating passwords posted at reception.

# Cafeteria and Wellness
Complimentary lunch is served Tuesday through Thursday from 11:45 AM to 1:30 PM. Quiet lactation rooms and prayer rooms are available on Floor 4.
""",
    )

    _write_md_or_txt(
        register(
            "hr_code_of_conduct.md",
            "hr_code_of_conduct",
            "Employee Code of Conduct",
            "hr",
            "public",
            ALL_ROLES,
        ),
        """# Employee Code of Conduct

## Core Principles
We maintain a respectful, inclusive, and harassment-free workplace across all offices and remote channels.

## Conflicts of Interest
Employees and interns must disclose outside consulting engagements or financial interests exceeding 2% ownership in any vendor or competitor.

## Reporting Concerns
Concerns can be reported to People Operations, any manager, or anonymously via the EthicsPoint portal at ethics.northstar.internal.
""",
    )

    _write_docx(
        register(
            "hr_remote_work_policy.docx",
            "hr_remote_work_policy",
            "Hybrid and Remote Work Policy",
            "hr",
            "internal",
            INTERNAL_ROLES,
        ),
        "Hybrid and Remote Work Policy",
        [
            (
                "Hybrid Schedule",
                [
                    "Hub-based employees work in-office at least 3 days per week (Tuesday, Wednesday, and Thursday are anchor days).",
                ],
            ),
            (
                "Home Office Stipend",
                [
                    "Full-time employees are eligible for a $1,000 ergonomic home office reimbursement every 24 months for desks, chairs, and monitors.",
                ],
            ),
            (
                "International Remote Work",
                [
                    "Employees may work remotely from an approved country for up to 20 business days per year with People Ops and Tax approval.",
                ],
            ),
        ],
    )

    _write_docx(
        register(
            "hr_compensation_bands.docx",
            "hr_compensation_bands",
            "2026 Compensation Bands and Bonus Targets",
            "hr",
            "confidential",
            ["hr", "finance", "executive"],
        ),
        "2026 Compensation Bands and Bonus Targets",
        [
            (
                "Compensation Philosophy",
                [
                    "Base salaries are benchmarked at the 75th percentile of San Francisco and New York technology peers.",
                ],
            ),
        ],
        table_section=(
            "Base Salary Bands by Level",
            [
                ["Level", "Base Salary Range", "Target Bonus", "Equity Refresh"],
                ["L3 Engineer", "$135,000 - $160,000", "10%", "$25,000 / yr"],
                ["L4 Senior", "$165,000 - $198,000", "15%", "$50,000 / yr"],
                ["L5 Staff", "$205,000 - $245,000", "20%", "$90,000 / yr"],
                ["L6 Principal", "$250,000 - $295,000", "25%", "$140,000 / yr"],
            ],
        ),
    )

    _write_pdf(
        register(
            "hr_performance_pip_guidelines.pdf",
            "hr_performance_pip_guidelines",
            "Performance Improvement Plan (PIP) Guidelines",
            "hr",
            "confidential",
            ["hr", "manager", "executive"],
        ),
        "Performance Improvement Plan (PIP) Guidelines",
        [
            (
                "Initiation Criteria",
                [
                    "A formal Performance Improvement Plan (PIP) requires documented coaching across two consecutive check-ins and HR Business Partner review.",
                ],
            ),
            (
                "Duration and Milestones",
                [
                    "Standard PIP duration is 60 calendar days with bi-weekly written milestone evaluations co-signed by the manager and HR.",
                ],
            ),
        ],
    )

    # ------------------------------------------------------------------
    # 2. Finance Department (7 docs)
    # ------------------------------------------------------------------
    _write_pdf(
        register(
            "fin_q3_revenue_report.pdf",
            "fin_q3_revenue_report",
            "Q3 2026 Financial Revenue Report",
            "finance",
            "confidential",
            ["finance", "executive"],
        ),
        "Q3 2026 Financial Revenue Report",
        [
            (
                "Headline Revenue Metrics",
                [
                    "Total Q3 2026 revenue reached $48.2 million, representing 29% year-over-year growth and exceeding the $46.0 million board plan.",
                    "Annual Recurring Revenue (ARR) closed Q3 at $186.5 million with Net Revenue Retention (NRR) of 119%.",
                ],
            ),
            (
                "Profitability and Cash Flow",
                [
                    "Gross margin improved to 78.4% driven by cloud compute optimization, and adjusted EBITDA margin was positive at 11.2% ($5.4 million).",
                ],
            ),
        ],
    )

    _write_docx(
        register(
            "fin_q4_budget_forecast.docx",
            "fin_q4_budget_forecast",
            "Q4 2026 Budget and Headcount Forecast",
            "finance",
            "confidential",
            ["finance", "executive"],
        ),
        "Q4 2026 Budget and Headcount Forecast",
        [
            (
                "Operating Expense Envelope",
                [
                    "Q4 non-headcount operating spend is capped at $14.8 million. Marketing events budget was reallocated by $600,000 toward enterprise customer workshops.",
                ],
            ),
            (
                "Hiring Plan",
                [
                    "Approved Q4 net-new headcount is limited to 18 roles: 10 in Engineering, 5 in Enterprise Sales, and 3 in Customer Success.",
                ],
            ),
        ],
    )

    _write_md_or_txt(
        register(
            "fin_expense_reimbursement.md",
            "fin_expense_reimbursement",
            "Expense Reimbursement Policy",
            "finance",
            "internal",
            INTERNAL_ROLES,
        ),
        """# Expense Reimbursement Policy

## Submission Deadlines
All business expenses must be submitted in Expensify within 14 calendar days of the transaction date. Claims older than 45 days require VP Finance exception approval.

## Approval Thresholds
| Expense Amount | Required Approver | Payout SLA |
| --- | --- | --- |
| Up to $500 | Direct Manager | 5 business days |
| $501 to $5,000 | Department VP | 7 business days |
| Over $5,000 | CFO / VP Finance | 10 business days |
""",
    )

    _write_md_or_txt(
        register(
            "fin_vendor_procurement.txt",
            "fin_vendor_procurement",
            "Vendor Procurement Policy",
            "finance",
            "internal",
            INTERNAL_ROLES,
        ),
        """Vendor Procurement Policy

# Purchase Order Requirements
A formal Purchase Order (PO) is mandatory before signing any vendor contract exceeding $2,500 annually.

# Competitive Bidding
Software or consulting engagements exceeding $25,000 require at least three written vendor quotes plus Security and Legal review prior to execution.
""",
    )

    _write_md_or_txt(
        register(
            "fin_payroll_schedule.txt",
            "fin_payroll_schedule",
            "Payroll Schedule and 401k Benefits",
            "finance",
            "internal",
            INTERNAL_ROLES,
        ),
        """Payroll Schedule and 401k Benefits

# Pay Dates
Salaried employees are paid semi-monthly on the 15th and last business day of each month via direct deposit. Hourly contractors and interns are paid bi-weekly every second Friday.

# 401k Retirement Match
The company matches 100% of employee 401(k) contributions up to 4% of eligible base salary, with immediate 100% vesting from day one.
""",
    )

    _write_pdf(
        register(
            "fin_audit_findings_2026.pdf",
            "fin_audit_findings_2026",
            "2026 Internal SOX Audit Findings",
            "finance",
            "restricted",
            ["finance", "executive"],
        ),
        "2026 Internal SOX Audit Findings",
        [
            (
                "Control Gaps Identified",
                [
                    "Two medium-severity access control gaps were identified in NetSuite journal-entry segregation of duties during Q2 testing.",
                ],
            ),
            (
                "Remediation Timeline",
                [
                    "Automated dual-approval workflows were deployed on August 12, 2026, and external auditors will re-test controls on November 10, 2026.",
                ],
            ),
        ],
    )

    _write_docx(
        register(
            "fin_ma_acquisition_memo.docx",
            "fin_ma_acquisition_memo",
            "Confidential M&A Memo: Project Atlas",
            "finance",
            "restricted",
            ["executive"],
        ),
        "Confidential M&A Memo: Project Atlas",
        [
            (
                "Transaction Overview",
                [
                    "Project Atlas is a proposed $120 million cash-and-stock acquisition of VectorGrid Labs, targeted to sign a non-binding LOI on November 18, 2026.",
                ],
            ),
            (
                "Strategic Rationale",
                [
                    "Acquiring VectorGrid accelerates our multi-region streaming analytics roadmap by 18 months and adds 42 enterprise logos.",
                ],
            ),
        ],
    )

    # ------------------------------------------------------------------
    # 3. Engineering Department (7 docs)
    # ------------------------------------------------------------------
    _write_md_or_txt(
        register(
            "eng_coding_standards.md",
            "eng_coding_standards",
            "Engineering Coding Standards",
            "engineering",
            "public",
            ALL_ROLES,
        ),
        """# Engineering Coding Standards

## Python Guidelines
All Python services target Python 3.12+, enforce PEP 8 formatting via `ruff`, require type annotations on public functions, and must maintain at least 85% unit test coverage in `pytest`.

## TypeScript Guidelines
Frontend and Node.js packages use TypeScript `strict: true` mode, ESLint, and Prettier. Avoid `any` types outside generated protobuf bindings.

## Code Review Rules
Every pull request requires at least one approving review from a code owner and passing CI checks before merging.
""",
    )

    _write_md_or_txt(
        register(
            "eng_git_workflow.txt",
            "eng_git_workflow",
            "Git Branching and Release Workflow",
            "engineering",
            "public",
            ALL_ROLES,
        ),
        """Git Branching and Release Workflow

# Branching Strategy
We use trunk-based development off `main`. Feature branches must follow `feat/<ticket>-short-desc` or `fix/<ticket>-short-desc` and be squash-merged once CI is green.

# Release Cadence
Production releases deploy automatically from `main` twice daily at 10:00 AM and 3:00 PM PT, except during Friday afternoon deployment freezes after 2:00 PM PT.
""",
    )

    _write_md_or_txt(
        register(
            "eng_incident_response_runbook.md",
            "eng_incident_response_runbook",
            "Production Incident Response Runbook",
            "engineering",
            "internal",
            ["employee", "engineering", "manager", "executive"],
        ),
        """# Production Incident Response Runbook

## Severity Levels and SLAs
| Severity | Definition | Acknowledgement SLA | Status Update Cadence |
| --- | --- | --- | --- |
| SEV1 | Complete outage or data loss | 15 minutes | Every 30 minutes |
| SEV2 | Major feature degraded (>20% users) | 30 minutes | Every 1 hour |
| SEV3 | Minor bug with workaround | 4 business hours | Daily |

## Escalation Process
Page the primary on-call engineer via PagerDuty. For SEV1 incidents, declare an incident channel `#inc-<id>` in Slack and assign an Incident Commander within 15 minutes.
""",
    )

    _write_pdf(
        register(
            "eng_cloud_architecture.pdf",
            "eng_cloud_architecture",
            "Cloud Infrastructure Architecture Overview",
            "engineering",
            "internal",
            ["engineering", "manager", "executive"],
        ),
        "Cloud Infrastructure Architecture Overview",
        [
            (
                "Compute and Kubernetes",
                [
                    "Core microservices run on AWS EKS clusters in `us-east-1` and `eu-west-1` using Terraform-managed node groups with Karpenter autoscaling.",
                ],
            ),
            (
                "Data Stores",
                [
                    "Primary transactional data resides in Amazon RDS PostgreSQL 16 (Multi-AZ), session caches in ElastiCache Redis, and analytical events in Snowflake.",
                ],
            ),
        ],
    )

    _write_docx(
        register(
            "eng_api_rate_limits.docx",
            "eng_api_rate_limits",
            "Public API Rate Limits Specification",
            "engineering",
            "internal",
            INTERNAL_ROLES,
        ),
        "Public API Rate Limits Specification",
        [
            (
                "Rate Limiting Enforcement",
                [
                    "API requests are throttled at the Envoy edge gateway using a token-bucket algorithm keyed by organization API token.",
                ],
            ),
        ],
        table_section=(
            "Rate Limits by Plan Tier",
            [
                ["Plan Tier", "Requests / Minute", "Burst Limit", "Daily Quota"],
                ["Starter", "120 req/min", "30", "50,000"],
                ["Growth", "600 req/min", "150", "500,000"],
                ["Enterprise", "3,000 req/min", "600", "5,000,000"],
            ],
        ),
    )

    _write_pdf(
        register(
            "eng_security_pen_test_2026.pdf",
            "eng_security_pen_test_2026",
            "2026 External Penetration Test Report",
            "engineering",
            "confidential",
            ["engineering", "legal", "executive"],
        ),
        "2026 External Penetration Test Report",
        [
            (
                "Summary of Findings",
                [
                    "An external pen test conducted by RedShield Security in August 2026 found 0 critical, 1 high-severity (IDOR in legacy export endpoint), and 3 medium findings.",
                ],
            ),
            (
                "Remediation Status",
                [
                    "The high-severity IDOR vulnerability (CVE-INTERNAL-2026-08) was patched within 24 hours and verified fixed on August 28, 2026.",
                ],
            ),
        ],
    )

    _write_md_or_txt(
        register(
            "eng_prod_credentials_rotation.txt",
            "eng_prod_credentials_rotation",
            "Production Credentials & KMS Rotation Policy",
            "engineering",
            "restricted",
            ["engineering", "executive"],
        ),
        """Production Credentials & KMS Rotation Policy

# Secret Lifetimes
All production database passwords and service-to-service mTLS certificates are issued dynamically via HashiCorp Vault with a maximum TTL of 30 days.

# Break-Glass Root Access
Root AWS IAM break-glass credentials are split via Shamir Secret Sharing across three VP Engineering hardware tokens and require dual-custody audit logging.
""",
    )

    # ------------------------------------------------------------------
    # 4. Legal Department (6 docs)
    # ------------------------------------------------------------------
    _write_md_or_txt(
        register(
            "legal_acceptable_use_policy.txt",
            "legal_acceptable_use_policy",
            "IT and AI Acceptable Use Policy",
            "legal",
            "public",
            ALL_ROLES,
        ),
        """IT and AI Acceptable Use Policy

# Device Security
Company laptops must have FileVault full-disk encryption enabled, automatic screen lock set to 5 minutes, and endpoint protection active.

# External AI Tools
Confidential customer data, source code, and financial figures must never be pasted into unapproved consumer AI chatbots. Only enterprise-contracted AI workspaces with zero data retention are permitted.
""",
    )

    _write_md_or_txt(
        register(
            "legal_data_privacy_gdpr.md",
            "legal_data_privacy_gdpr",
            "GDPR and Data Privacy Compliance Policy",
            "legal",
            "internal",
            INTERNAL_ROLES,
        ),
        """# GDPR and Data Privacy Compliance Policy

## Data Subject Access Requests (DSAR)
All customer deletion or export requests (DSARs) must be logged in OneTrust and fulfilled within 30 calendar days.

## Breach Notification
Any confirmed personal data breach must be escalated to the Data Protection Officer immediately so supervisory authorities can be notified within 72 hours under GDPR Article 33.
""",
    )

    _write_md_or_txt(
        register(
            "legal_open_source_license_policy.md",
            "legal_open_source_license_policy",
            "Open Source Software License Policy",
            "legal",
            "internal",
            ["employee", "engineering", "legal", "manager", "executive"],
        ),
        """# Open Source Software License Policy

## Pre-Approved Licenses
Permissive licenses including MIT, Apache-2.0, BSD-2-Clause, and BSD-3-Clause are pre-approved for use in production services.

## Restricted Licenses
Copyleft licenses such as GPLv3 and AGPLv3 are strictly prohibited inside proprietary closed-source repositories without written General Counsel sign-off.
""",
    )

    _write_docx(
        register(
            "legal_nda_templates_guide.docx",
            "legal_nda_templates_guide",
            "NDA Templates and Contracting Guide",
            "legal",
            "internal",
            ["employee", "legal", "manager", "executive"],
        ),
        "NDA Templates and Contracting Guide",
        [
            (
                "Mutual vs One-Way NDAs",
                [
                    "Use the standard Mutual NDA template (v4.2) for prospective enterprise partnerships where both parties share technical roadmaps.",
                    "Standard NDA confidentiality term is 3 years from effective date; any perpetual trade secret edits require Legal counsel review.",
                ],
            ),
        ],
    )

    _write_pdf(
        register(
            "legal_litigation_hold_notice.pdf",
            "legal_litigation_hold_notice",
            "Confidential Litigation Hold Notice: Case 2026-CV-441",
            "legal",
            "confidential",
            ["legal", "executive"],
        ),
        "Confidential Litigation Hold Notice: Case 2026-CV-441",
        [
            (
                "Preservation Mandate",
                [
                    "Effective September 1, 2026, all Slack messages, emails, and design documents referencing StreamSync Patent US-11,402,918 are under mandatory legal hold.",
                ],
            ),
            (
                "Auto-Deletion Suspension",
                [
                    "IT has suspended 90-day Slack retention purging for custodians listed in Schedule A until General Counsel issues a written release.",
                ],
            ),
        ],
    )

    _write_md_or_txt(
        register(
            "legal_whistleblower_investigations.txt",
            "legal_whistleblower_investigations",
            "Whistleblower Investigation Protocol",
            "legal",
            "restricted",
            ["legal", "executive"],
        ),
        """Whistleblower Investigation Protocol

# Intake and Triage
All EthicsPoint whistleblower reports involving accounting, executive misconduct, or regulatory violations are routed exclusively to General Counsel and the Audit Committee Chair.

# Non-Retaliation
Retaliation against any good-faith reporter is grounds for immediate termination.
""",
    )

    # ------------------------------------------------------------------
    # 5. Executive / Strategy & Undeclared-Rule Doc (4 docs)
    # ------------------------------------------------------------------
    _write_md_or_txt(
        register(
            "exec_company_okrs_2026.md",
            "exec_company_okrs_2026",
            "2026 Company Annual OKRs",
            "executive",
            "internal",
            INTERNAL_ROLES,
        ),
        """# 2026 Company Annual OKRs

## Objective 1: Accelerate Enterprise Growth
Reach $200 million ending ARR by Q4 2026 while maintaining Net Revenue Retention above 118%.

## Objective 2: Platform Reliability
Achieve 99.99% core API availability and keep SEV1 incident mean-time-to-recovery under 30 minutes.
""",
    )

    _write_pdf(
        register(
            "exec_board_deck_summary.pdf",
            "exec_board_deck_summary",
            "Q3 2026 Board of Directors Executive Summary",
            "executive",
            "restricted",
            ["executive"],
        ),
        "Q3 2026 Board of Directors Executive Summary",
        [
            (
                "Cash Runway and Capitalization",
                [
                    "Cash and marketable securities stand at $142 million as of September 30, 2026, providing 34 months of runway at current burn.",
                ],
            ),
            (
                "Strategic Milestones",
                [
                    "Board approved preliminary S-1 readiness audit targeting a potential IPO window in Q3 2027 subject to market conditions.",
                ],
            ),
        ],
    )

    _write_docx(
        register(
            "exec_layoff_restructuring_plan.docx",
            "exec_layoff_restructuring_plan",
            "Confidential Restructuring Plan: Project Horizon",
            "executive",
            "restricted",
            ["executive"],
        ),
        "Confidential Restructuring Plan: Project Horizon",
        [
            (
                "Proposed Organizational Changes",
                [
                    "Project Horizon evaluates consolidating two legacy regional support teams in Q1 2027, impacting approximately 14 positions with 12-week severance packages.",
                ],
            ),
        ],
    )

    # 32nd document: intentionally NOT registered in access_rules.json!
    # Must default to most restrictive setting (sensitivity="restricted", allowed_roles=["executive"])
    _write_md_or_txt(
        target_dir / "unclassified_legacy_notes.txt",
        """Legacy Vendor & Pricing Secret Notes

# Unclassified Internal Pricing Note
Enterprise legacy contract discount floor is 18% off list price, approved only by the CEO under code name Orion-Discount-2026.
""",
    )

    rules_path = target_dir / "access_rules.json"
    rules_path.write_text(json.dumps(access_rules, indent=2), encoding="utf-8")
    return len(list(target_dir.glob("*"))) - 1, rules_path


if __name__ == "__main__":
    doc_count, rules_file = generate_corpus()
    print(f"Generated {doc_count} company documents and {rules_file}")
