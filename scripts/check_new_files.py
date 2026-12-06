"""Script para inspeccionar los nuevos archivos agregados por el usuario."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)

# Inspeccionar el PDF nuevo
pdf_path = os.path.join(ROOT, "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf")
try:
    import pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        print(f"PDF: {os.path.basename(pdf_path)}")
        print(f"  Paginas: {len(pdf.pages)}")
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            rects = page.rects
            lines = page.lines
            curves = page.curves
            print(f"  Pag {i+1}: {len(text)} chars texto, {len(rects)} rects, {len(lines)} lines, {len(curves)} curves")
            if text:
                print(f"  Texto: {text[:400]}")
except Exception as e:
    print(f"Error PDF: {e}")

# Inspeccionar el DXF en raiz (mismo que samples?)
dxf_root = os.path.join(ROOT, "camados.DXF")
dxf_sample = os.path.join(ROOT, "samples", "camados.dxf")
try:
    import hashlib
    h1 = hashlib.md5(open(dxf_root, "rb").read()).hexdigest()
    h2 = hashlib.md5(open(dxf_sample, "rb").read()).hexdigest()
    print(f"\ncamados.DXF (raiz) MD5: {h1}")
    print(f"camados.dxf (samples) MD5: {h2}")
    print(f"Son identicos: {h1 == h2}")
except Exception as e:
    print(f"Error DXF: {e}")

print("\nListo.")
