"""Build a bilingual (Korean + English) Word summary with python-docx."""
import os
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "PROJECT_SUMMARY.docx"))

NAVY = RGBColor(0x0F, 0x2A, 0x43)
BLUE = RGBColor(0x0F, 0x4C, 0x81)
INK = RGBColor(0x24, 0x33, 0x3E)

doc = Document()
# default font that renders both Hangul and Latin
normal = doc.styles["Normal"]
normal.font.name = "Malgun Gothic"
normal.font.size = Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
for h in ("Heading 1", "Heading 2", "Title"):
    st = doc.styles[h]
    st.font.name = "Malgun Gothic"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")


def H(text, level=1, color=BLUE):
    p = doc.add_heading(text, level=level)
    for r in p.runs:
        r.font.color.rgb = color
    return p


def P(text, bold=False, size=11, color=INK):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold; r.font.size = Pt(size); r.font.color.rgb = color
    return p


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    return p


def comparison_table(rows, header):
    t = doc.add_table(rows=1, cols=3)
    t.style = "Light Grid Accent 1"
    hdr = t.rows[0].cells
    for i, htext in enumerate(header):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(htext)
        run.bold = True
    for r in rows:
        cells = t.add_row().cells
        for i, val in enumerate(r):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(val)
    return t


def add_summary(lang):
    if lang == "ko":
        H("프로젝트 요약 — 쉽게 설명", 0, NAVY)
        H("문제", 1)
        P("공장 이미지에서 결함(스크래치, 찍힘, 부품 누락)을 찾고 싶은데, 처음 보는 제품의 "
          "정상 사진 1~2장만 가지고 해야 합니다. 결함 예시도, 재학습도 없습니다. 이걸 "
          "few-shot 이상탐지라고 합니다.")
        H("전체를 관통하는 하나의 아이디어", 1)
        P("사진을 넣으면 신경망이 각 조각(패치)을 숫자 벡터로 바꿉니다. 어떤 제품의 '정상' "
          "패치들은 그 공간 안에서 하나의 평평한 면(surface) 근처에 모여 삽니다. 결함은 그 "
          "면에서 튀어나온 패치예요. 그래서: 패치가 면에서 얼마나 튀어나왔는지 재면 = 이상 점수.")
        H("Model 3를 만드는 세 가지 방법 (지금 고르는 부분)", 1)
        comparison_table([
            ["FiLM (기존)", "쿼리 이미지 자신의 특징을 변형", "붕괴 — 결함이 스스로를 정상처럼 숨김 (0.78)"],
            ["직접 PCA (SubspaceAD)", "새 제품마다 정상 면을 즉석 계산", "강력하지만 1~2장이면 흔들림 (경쟁 모델)"],
            ["Amortized 부분공간 (우리 것)", "좋은 면을 그리는 법을 학습", "우리에게 최적 — 1~2장에서도 안정적"],
        ], ["방법", "하는 일", "판정"])
        P("FiLM은 쿼리가 자기를 바꿀 수 있어 결함이 속일 수 있어요. 우리 방식은 정상 면을 "
          "정상 참조 사진으로만 정의하고 쿼리는 재기만 하니 속일 수 없습니다. 구조적으로 안전.")
        H("지금까지 보인 것 (통제 실험, 실제 수치)", 1)
        P("참조 사진 1장만으로 우리 방식은 0.90, 일반 PCA는 0.55 (높을수록 좋음). 이점은 "
          "1~2장에서 가장 크고 사진이 많아질수록 줄어듭니다 — 데이터가 가장 부족할 때 이깁니다. "
          "제품들이 공통 구조를 전혀 공유하지 않으면 이점이 사라져요(예상대로) — 즉 진짜 효과입니다.")
        H("정직한 한 가지 한계", 1)
        P("아주 강한 백본(DINOv2)에선 일반 PCA도 이미 훌륭해서(~98%) 이점이 작습니다. 약한 "
          "특징에선 큽니다. 그래서 둘 다 실험합니다 — 그 대비 자체가 이야기의 일부예요.")
        H("현재 상태", 1)
        for b in ["방법 구현·테스트 완료, 정상 작동.",
                  "통제 실험 결과 완료 (위 수치).",
                  "실제 데이터셋(MVTec) 수치 — GPU 실행 필요 (명령어 준비 완료).",
                  "논문 초안 + 슬라이드 완료; 최종 표는 GPU 실행 후 채움.",
                  "지도교수 승인 2건 (DINOv2 사용, Model 3 전환)."]:
            bullet(b)
        H("결론", 1)
        P("Model 3 = amortized(메타러닝) 부분공간. 안전하고, 우리의 기여이며, 중요한 1~2장 "
          "상황에서 정확히 이깁니다.", bold=True, color=NAVY)
    else:
        H("Project Summary — in plain language", 0, NAVY)
        H("The problem", 1)
        P("We want to spot defects in factory images (scratches, dents, missing parts) when we "
          "only have 1-2 'good' photos of a product we've never seen before. No defect examples, "
          "no retraining. This is few-shot anomaly detection.")
        H("The one idea behind everything", 1)
        P("A neural network turns each patch of a photo into a point in space. The 'normal' "
          "patches of a product sit near a flat surface in that space. A defect is a patch that "
          "sticks OUT of the surface. So: measure how far a patch sticks out = the anomaly score.")
        H("Three ways to do Model 3 (the choice we are making)", 1)
        comparison_table([
            ["FiLM (old)", "Lets the query image reshape its own features", "Broken - a defect can disguise itself as normal (0.78)"],
            ["Direct PCA (SubspaceAD)", "Recompute the normal surface per product", "Strong, but wobbly with only 1-2 photos (the competitor)"],
            ["Amortized subspace (ours)", "Learn how to draw a good surface from few photos", "Best for us - stable even with 1-2 photos"],
        ], ["Option", "What it does", "Verdict"])
        P("FiLM lets the query change itself, so a defect can cheat. Ours defines the surface "
          "only from the good reference photos and just measures the query against it - it can't "
          "cheat. Safe by design.")
        H("What we have shown (controlled test, real numbers)", 1)
        P("With only 1 reference photo, our method scores 0.90 vs 0.55 for plain PCA (higher is "
          "better). The advantage is biggest with 1-2 photos and shrinks as you add more - we win "
          "where data is scarcest. When products share no structure, our benefit vanishes (as "
          "expected), so the gain is real, not a trick.")
        H("The one honest catch", 1)
        P("On a very strong backbone (DINOv2), plain PCA is already excellent (~98%), so our "
          "benefit is small there; on weaker features it is large. So we test both - that contrast "
          "is part of the story.")
        H("Where things stand", 1)
        for b in ["Method coded, tested, and working.",
                  "Controlled results done (numbers above).",
                  "Real MVTec numbers - need a GPU run (one command, ready).",
                  "Paper draft + slides done; final table fills after the GPU run.",
                  "Two small advisor approvals (use DINOv2; switch Model 3 to this)."]:
            bullet(b)
        H("Bottom line", 1)
        P("Model 3 = the amortized (meta-learned) subspace. It is safe, it is our contribution, "
          "and it wins exactly in the hard 1-2-shot setting we care about.", bold=True, color=NAVY)


add_summary("ko")
doc.add_page_break()
add_summary("en")
doc.save(OUT)
print("Saved", OUT)
