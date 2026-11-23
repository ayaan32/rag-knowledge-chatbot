"""Generate data/kb/vendor_onboarding.pdf (a 2-page sample PDF) so the PDF loader is exercised."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES = [
    [
        ("Title", "Vendor Onboarding and Third-Party Risk Procedure"),
        ("BodyText", "Owner: Procurement and Information Security. Version 1.1. Effective 1 June 2026."),
        ("Heading2", "1. Due Diligence"),
        ("BodyText", "Every new vendor must complete the third-party risk questionnaire before a purchase order is raised. "
         "Vendors that will process Restricted data must also provide a current ISO 27001 certificate or SOC 2 Type II report."),
        ("Heading2", "2. Risk Tiers"),
        ("BodyText", "Vendors are assigned a risk tier. Tier 1 (critical) vendors are reassessed every twelve months, "
         "Tier 2 vendors every twenty-four months, and Tier 3 vendors only at contract renewal."),
    ],
    [
        ("Heading2", "3. Data Processing Agreements"),
        ("BodyText", "A Data Processing Agreement (DPA) must be signed with any vendor that processes personal data on behalf of the Company. "
         "Sub-processors must be notified to the Company at least thirty (30) days before they begin processing."),
        ("Heading2", "4. Payment Terms"),
        ("BodyText", "Standard vendor payment terms are forty-five (45) days from the date of a valid invoice. "
         "Payment terms shorter than thirty days require approval from the Finance Director."),
        ("Heading2", "5. Offboarding"),
        ("BodyText", "When a vendor relationship ends, all Company data must be returned or deleted within thirty (30) days, "
         "and the vendor must provide written certification of deletion."),
    ],
]


def main(out: Path = Path("data/kb/vendor_onboarding.pdf")) -> None:
    styles = getSampleStyleSheet()
    flow = []
    for i, page in enumerate(PAGES):
        for style, text in page:
            flow += [Paragraph(text, styles[style]), Spacer(1, 8)]
        if i < len(PAGES) - 1:
            flow.append(PageBreak())
    SimpleDocTemplate(str(out), pagesize=A4).build(flow)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
