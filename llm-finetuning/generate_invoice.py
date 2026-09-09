#!/usr/bin/env python3
"""Generate invoice PDF for StarMax Solution"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_RIGHT, TA_CENTER
from datetime import datetime

def create_invoice():
    # PDF setup
    pdf_file = "StarMax_Invoice_2200.pdf"
    doc = SimpleDocTemplate(pdf_file, pagesize=A4)
    elements = []

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=28,
        textColor=colors.HexColor('#333333'),
        spaceAfter=10,
        alignment=TA_LEFT
    )

    company_style = ParagraphStyle(
        'Company',
        parent=styles['Normal'],
        fontSize=18,
        textColor=colors.HexColor('#0066cc'),
        fontName='Helvetica-Bold',
        spaceAfter=5
    )

    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.HexColor('#666666')
    )

    section_title_style = ParagraphStyle(
        'SectionTitle',
        parent=styles['Normal'],
        fontSize=10,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor('#333333'),
        spaceAfter=5
    )

    # Header
    elements.append(Paragraph("INVOICE", title_style))
    elements.append(Paragraph("StarMax Solution", company_style))
    elements.append(Paragraph("Kolkata, West Bengal", normal_style))
    elements.append(Spacer(1, 0.3*inch))

    # Invoice details table
    invoice_data = [
        ['INVOICE TO:', 'INVOICE DETAILS:'],
        ['Md Tausif H', 'Invoice No: INV-2026-001'],
        ['Mobile: 7003732419', f'Date: {datetime.now().strftime("%B %d, %Y")}'],
        ['', f'Due Date: {datetime.now().strftime("%B %d, %Y")}']
    ]

    details_table = Table(invoice_data, colWidths=[3*inch, 3*inch])
    details_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#333333')),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TEXTCOLOR', (0, 1), (-1, -1), colors.HexColor('#666666')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))

    elements.append(details_table)
    elements.append(Spacer(1, 0.4*inch))

    # Items table
    items_data = [
        ['Description', 'Quantity', 'Unit Price', 'Amount'],
        ['Product/Service', '1', '₹2,200.00', '₹2,200.00']
    ]

    items_table = Table(items_data, colWidths=[3*inch, 1*inch, 1.2*inch, 1.3*inch])
    items_table.setStyle(TableStyle([
        # Header row
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#333333')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
        ('ALIGN', (1, 0), (1, 0), 'CENTER'),
        ('ALIGN', (2, 0), (-1, 0), 'RIGHT'),
        # Data rows
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TEXTCOLOR', (0, 1), (-1, -1), colors.HexColor('#666666')),
        ('ALIGN', (0, 1), (0, -1), 'LEFT'),
        ('ALIGN', (1, 1), (1, -1), 'CENTER'),
        ('ALIGN', (2, 1), (-1, -1), 'RIGHT'),
        # Borders
        ('LINEBELOW', (0, 1), (-1, -1), 0.5, colors.HexColor('#dddddd')),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
    ]))

    elements.append(items_table)
    elements.append(Spacer(1, 0.3*inch))

    # Total section
    total_data = [
        ['', '', 'Subtotal:', '₹2,200.00'],
        ['', '', '', ''],
        ['', '', 'Total Amount:', '₹2,200.00']
    ]

    total_table = Table(total_data, colWidths=[3*inch, 1*inch, 1.2*inch, 1.3*inch])
    total_table.setStyle(TableStyle([
        ('FONTNAME', (2, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (2, 0), (-1, 0), 11),
        ('ALIGN', (2, 0), (-1, -1), 'RIGHT'),
        ('TEXTCOLOR', (2, 0), (-1, 0), colors.HexColor('#333333')),
        # Grand total
        ('FONTNAME', (2, 2), (-1, 2), 'Helvetica-Bold'),
        ('FONTSIZE', (2, 2), (-1, 2), 14),
        ('TEXTCOLOR', (2, 2), (-1, 2), colors.HexColor('#0066cc')),
        ('LINEABOVE', (2, 2), (-1, 2), 2, colors.HexColor('#333333')),
        ('TOPPADDING', (2, 2), (-1, 2), 10),
    ]))

    elements.append(total_table)
    elements.append(Spacer(1, 0.8*inch))

    # Footer
    footer_style = ParagraphStyle(
        'Footer',
        parent=styles['Normal'],
        fontSize=9,
        textColor=colors.HexColor('#666666'),
        alignment=TA_CENTER
    )

    elements.append(Paragraph("Thank you for your business!", footer_style))
    elements.append(Paragraph("StarMax Solution, Kolkata", footer_style))

    # Build PDF
    doc.build(elements)
    print(f"Invoice generated: {pdf_file}")

if __name__ == "__main__":
    create_invoice()
