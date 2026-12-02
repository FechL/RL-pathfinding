#!/usr/bin/env python3
"""Build the three evidence-based A*-guided Indonesian research reports."""
import json, sys
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/astar_guided'
DATA=json.loads((BASE/'analysis/study_v1/analysis_summary.json').read_text())
REPORTS=ROOT/'reports/astar_guided'; REPORTS.mkdir(parents=True,exist_ok=True)
FIG=BASE/'analysis/study_v1/figures'
SRC_COMMIT='1db216af90f3161a4d80bbb14fbe32dffd8f792e'
QID='astar_q_seed42_v1_50k'; S50ID='astar_sac_seed42_v1_matched50k'; S100ID='astar_sac_seed42_v1_extended100k'

refs=[
 '[1] Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A Formal Basis for the Heuristic Determination of Minimum Cost Paths. IEEE Transactions on Systems Science and Cybernetics, 4(2), 100-107. doi:10.1109/TSSC.1968.300136.',
 '[2] Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8, 279-292. doi:10.1007/BF00992698.',
 '[3] Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd ed.). MIT Press.',
 '[4] Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. Proceedings of ICML, PMLR 80, 1861-1870.',
 '[5] Tai, L., Paolo, G., & Liu, M. (2017). Virtual-to-real deep reinforcement learning: Continuous control of mobile robots for mapless navigation. Proceedings of IEEE/RSJ IROS. doi:10.1109/IROS.2017.8202134.'
]
def fig(name,caption): return ('figure',(FIG/name,caption))

common_method=[
 ('h','Lingkungan dan pembagian navigasi'),
 ('p','Maze Webots asli diubah menjadi geometri 2D untuk simulator kinematik dengan 217 dinding. A* pada grid 0,1 m dan konektivitas 8 menghitung satu rute aman dengan clearance 0,087 m, lalu memberi kedua policy subgoal berjarak sekitar 0,4 m. A* hanya menghasilkan subgoal navigasi. Policy terpelajar tetap memilih kecepatan linear dan yaw rate pada setiap keputusan; tidak ada perintah gerak yang berasal dari planner.'),
 ('p','Observasi numerik berisi lima sektor LiDAR, bearing dan jarak terhadap subgoal, serta kecepatan roda. Aksi lingkungan adalah pasangan kontinu (v, omega), dibatasi 0 sampai 0,23 m/s dan -2,7 sampai 2,7 rad/s. Reward menggabungkan kemajuan ke subgoal, clearance, biaya waktu, bonus goal, dan penalti tabrakan. Timeout simulasi 300 detik.'),
 ('p','Semua hasil di laporan ini berasal dari simulator kinematik dengan geometry dari world.wbt. Validasi Gymnasium dan rute telah lulus, tetapi belum ada validasi fisika Webots maupun robot nyata. Karena itu angka ini menggambarkan kondisi model, bukan klaim performa perangkat fisik.'),
]
refs_items=[('h','Referensi'),*[("p",r) for r in refs]]

q_sections=[
 ('p','Laporan ini mencatat eksperimen Tabular Q-Learning sebagai pengendali gerak kontinu ternumerisasi di bawah navigasi A*. Dalam 50.000 keputusan training, agent membangun tabel sparse, tetapi frozen evaluation menunjukkan 0 dari 12 keberhasilan dan 12 dari 12 episode berakhir tabrakan. Hasil ini tidak mendukung klaim bahwa konfigurasi ini berhasil menavigasi maze.'),
 *common_method,
 ('h','Metode Q-Learning'),
 ('p','Q-Learning memperbarui nilai aksi dengan target TD: Q(s,a) <- Q(s,a) + alpha [r + gamma (1-terminated) max_a Q(s\',a) - Q(s,a)]. Implementasi memakai alpha 0,15, gamma 0,99, epsilon turun dari 1,0 ke 0,05 selama 80.000 langkah, dan tabel sparse berpresisi state-key empat desimal. Aksi adalah 64 kandidat pasangan numerik yang tetap; tidak diberi nama sebagai gerak diskret.'),
 ('p','Batas eksperimen adalah 50.000 langkah, 30 menit, dan 2 GiB RSS proses. Run berhenti oleh step budget, mencapai 50.000 baris telemetry dalam 146,65 detik. Terukur 49.818 state key dan 49.997 pasangan state-aksi. Puncak RSS sampling sekitar 162.795.520 byte; penggunaan CPU proses rata-rata sekitar 100 persen dari satu core.'),
 ('h','Hasil evaluasi'),
 ('table',[['Ukuran','Hasil Q-Learning'],['Training decisions','50.000'],['State / pasangan state-aksi','49.818 / 49.997'],['Frozen evaluation','12 episode; 0 sukses'],['Episode tabrakan','12 dari 12'],['Rata-rata langkah sampai terminal','10,5'],['Rata-rata panjang lintasan','0,160 m'],['Rata-rata return','-101,04']]),
 fig('q_table_growth.png','Gambar 1. Pertumbuhan state dan pasangan state-aksi dari telemetry per langkah.'),
 ('h','Pembahasan dan batasan'),
 ('p','Evaluasi memperlihatkan tabrakan dini yang konsisten, sehingga rata-rata langkah dan lintasan pendek bukan tanda efisiensi. Penyebab tidak diisolasi oleh desain eksperimen ini. Tabel memperoleh hampir satu state baru per langkah pada presisi yang dipilih, sehingga pengalaman berulang yang diperlukan untuk generalisasi terbatas. Satu seed dan satu maze juga tidak cukup untuk menyimpulkan perilaku umum Tabular Q-Learning.'),
 ('table',[['Provenance','Nilai'],['Run ID',QID],['Artefak','output/astar_guided/q_learning/'+QID+'/'],['Source commit training',SRC_COMMIT],['SHA-256 protokol',DATA['protocol_sha256']]]),
 *refs_items]

sac_sections=[
 ('p','Laporan ini mengevaluasi SAC sebagai policy gerak kontinu di bawah subgoal navigasi A*. Training matched 50.000 langkah diikuti ekstensi sampai total 100.000 langkah. SAC tidak berhasil mencapai goal pada frozen evaluation, tetapi jumlah episode tabrakan turun dari 1/12 setelah 50k menjadi 0/12 setelah 100k pada heading yang sama.'),
 *common_method,
 ('h','Metode SAC'),
 ('p','SAC adalah actor-critic off-policy dengan objektif entropi maksimum. Actor Gaussian squashed menghasilkan aksi kontinu, dua critic mengestimasi Q, dan replay buffer menyimpan transisi. Konfigurasi memakai MLP [256,256], learning starts 5.000, replay capacity 100.000, batch 256, learning rate 3e-4, gamma 0,99, tau 0,005, dan ent_coef auto. Agent membuat seluruh pasangan motor pada setiap langkah.'),
 ('p','Run matched dimulai fresh pada seed 42 dengan resource cap 4 jam dan 4 GiB RSS. Setelah 50.000 langkah dan 45.000 update gradien, checkpoint itu dilanjutkan untuk 50.000 langkah lagi. Ekstensi berakhir pada total 100.000 langkah dan 95.000 update; waktu cumulative 1.471,68 detik. Puncak RSS sampling sekitar 424.054.784 byte; CPU rata-rata sekitar 800 persen terhadap satu core menurut metrik proses multi-core.'),
 ('h','Hasil frozen evaluation'),
 ('table',[['Ukuran','SAC matched 50k','SAC extended 100k'],['Sukses','0/12','0/12'],['Episode tabrakan','1/12','0/12'],['Mean keputusan sampai terminal','1.724,3','1.875,0'],['Mean panjang lintasan','3,208 m','6,269 m'],['Mean return','-175,87','-173,96'],['Gradient updates','45.000','95.000 total']]),
 fig('sac_actor_loss.png','Gambar 1. Actor loss yang dicatat SAC. Skala ini berbeda makna dari TD error Q-Learning.'),
 fig('continuous_actions.png','Gambar 2. Distribusi aksi motor kontinu SAC yang terekam selama training.'),
 ('h','Pembahasan dan batasan'),
 ('p','Ekstensi memperpanjang gerak dan menghilangkan tabrakan pada sampel heading tetap, tetapi tidak menghasilkan sukses. Karena heading evaluasi digunakan kembali untuk membandingkan checkpoint, hasil ekstensi bukan generalisasi ke set uji independen. Kinerja pada maze atau seed lain belum diuji. SAC juga tetap berada pada batas step budget; kriteria stop sukses 10/12 tanpa tabrakan tidak tercapai.'),
 ('table',[['Provenance','Nilai'],['Run matched',S50ID],['Run ekstensi',S100ID],['Direktori artefak','output/astar_guided/sac/'],['Source commit training',SRC_COMMIT],['SHA-256 protokol',DATA['protocol_sha256']]]),
 *refs_items]

compare_sections=[
 ('p','Eksperimen ini memisahkan navigasi global dan kontrol gerak: A* memberi rute/subgoal bersama, sementara Q-Learning dan SAC menentukan aksi motor kontinu. Pada budget matched 50.000 keputusan, kedua agent meraih 0/12 sukses. Q-Learning bertabrakan pada seluruh episode; SAC hanya 1/12. Setelah SAC diperpanjang sampai 100.000 keputusan, hasilnya tetap 0/12 sukses namun 0/12 tabrakan. Jadi data mendukung perbedaan keselamatan pada sampel kecil, bukan keberhasilan navigasi.'),
 *common_method,
 ('h','Desain komparatif'),
 ('p','Q-Learning dilatih 50.000 langkah; SAC dilatih fresh 50.000 langkah untuk matched comparison, lalu di-resume ke 100.000 total langkah. Frozen evaluation memakai 12 heading identik yang dihasilkan dengan seed 20261129. Checkpoint Q 50k dan SAC 50k/100k diuji deterministik. Aturan eksperimen meminta berhenti bila minimal 10/12 sukses dengan nol tabrakan; kriteria ini tidak tercapai dan batas total 100k menghentikan SAC.'),
 ('table',[['Metrik','Q 50k','SAC 50k','SAC 100k'],['Goal successes','0/12','0/12','0/12'],['Episodes with collision','12/12','1/12','0/12'],['Mean steps to terminal','10,5','1.724,3','1.875,0'],['Mean path length','0,160 m','3,208 m','6,269 m'],['Mean return','-101,04','-175,87','-173,96'],['Training wall time','146,65 s','643,55 s','1.471,68 s cumulative'],['Peak RSS sampled','163 MB','419 MB','424 MB']]),
 fig('evaluation_steps.png','Gambar 1. Jumlah keputusan per episode evaluasi frozen pada heading yang berpasangan.'),
 fig('training_reward.png','Gambar 2. Reward rata-rata per 1.000 keputusan; rentang training berbeda ditandai oleh kurva.'),
 ('h','Interpretasi'),
 ('p','Perbedaan steps, return, dan panjang lintasan harus dibaca bersama outcome terminal. Q berhenti cepat karena tabrakan; durasi yang singkat adalah kegagalan. SAC bergerak lebih jauh dan lebih lama tanpa tabrakan setelah ekstensi, namun timeout tetap dihitung gagal. A* yang sama membantu navigasi dan memberi informasi subgoal pada observasi serta reward; oleh karena itu kesimpulan berlaku untuk kontrol RL di bawah bantuan planner, bukan navigasi mapless murni.'),
 ('p','Ini adalah satu seed training, satu maze, 12 heading evaluation, dan satu simulator kinematik. Variasi seed, confidence interval, validasi fisika Webots, robustness terhadap noise, dan pengujian hardware belum tersedia. Hasil tidak membuktikan signifikansi statistik atau superioritas algoritma secara umum.'),
 ('table',[['Provenance','Nilai'],['Run IDs',QID+'; '+S50ID+'; '+S100ID],['SHA-256 heading evaluasi',DATA['evaluation_heading_hash']],['Source commit training',SRC_COMMIT],['SHA-256 world',DATA['world_sha256']],['SHA-256 protokol',DATA['protocol_sha256']]]),
 *refs_items]

reports=[('q_learning','Pengujian Tabular Q Learning','Pengendali gerak kontinu dengan navigasi A*',q_sections),('sac','Pengujian Soft Actor Critic','Pengendali kontinu pada navigasi A*',sac_sections),('comparative','Analisis Perbandingan Q Learning dan SAC','Navigasi A* dengan pengendali gerak reinforcement learning',compare_sections)]

NAVY='20354A'; BLUE='2D6A87'; LIGHT='EAF0F4'; GRAY='586773'
def shade(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)
def set_repeat_table_header(row):
    trPr=row._tr.get_or_add_trPr(); el=OxmlElement('w:tblHeader'); el.set(qn('w:val'),'true'); trPr.append(el)
def word_doc(title,subtitle,sections,out):
    d=Document(); sec=d.sections[0]; sec.top_margin=Inches(.55); sec.bottom_margin=Inches(.55); sec.left_margin=Inches(.8); sec.right_margin=Inches(.8)
    styles=d.styles; styles['Normal'].font.name='Arial'; styles['Normal'].font.size=Pt(10); styles['Normal'].font.color.rgb=RGBColor(35,45,54)
    styles['Normal'].paragraph_format.space_after=Pt(5); styles['Normal'].paragraph_format.line_spacing=1.05
    for sn,size,color in [('Heading 1',15,NAVY),('Heading 2',11,BLUE)]:
        st=styles[sn]; st.font.name='Arial'; st.font.size=Pt(size); st.font.bold=True; st.font.color.rgb=RGBColor.from_string(color); st.paragraph_format.space_before=Pt(14); st.paragraph_format.space_after=Pt(5)
    title_style=styles['Title']; title_style.font.name='Arial'; title_style.font.size=Pt(21); title_style.font.bold=True; title_style.font.color.rgb=RGBColor.from_string(NAVY)
    if title_style._element.pPr is not None:
        border=title_style._element.pPr.find(qn('w:pBdr'))
        if border is not None: title_style._element.pPr.remove(border)
    titlep=d.add_paragraph(); titlep.style='Title'; titlep.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=titlep.add_run(title); run.font.name='Arial'; run.font.size=Pt(21); run.font.bold=True; run.font.color.rgb=RGBColor.from_string(NAVY)
    sub=d.add_paragraph(); sub.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=sub.add_run(subtitle); r.italic=True; r.font.size=Pt(12); r.font.color.rgb=RGBColor.from_string(BLUE)
    meta=d.add_paragraph(); meta.alignment=WD_ALIGN_PARAGRAPH.CENTER; meta.add_run('Rafliansyah | Micromouse | 29 November 2026').font.size=Pt(10)
    d.add_paragraph('Studi A*-guided Q-Learning vs SAC | Simulator kinematik | Seed training 42',style='Subtitle').alignment=WD_ALIGN_PARAGRAPH.CENTER
    for kind,val in sections:
        if kind=='h': d.add_heading(val,level=1)
        elif kind=='p': d.add_paragraph(val)
        elif kind=='table':
            t=d.add_table(rows=1,cols=len(val[0])); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style='Light Shading Accent 1'
            for j,txt in enumerate(val[0]): t.rows[0].cells[j].text=txt; shade(t.rows[0].cells[j],NAVY)
            set_repeat_table_header(t.rows[0])
            for cell in t.rows[0].cells:
                for p in cell.paragraphs:
                    for r in p.runs: r.font.bold=True; r.font.color.rgb=RGBColor(255,255,255); r.font.size=Pt(9)
            for row in val[1:]:
                cells=t.add_row().cells
                for j,txt in enumerate(row):
                    cells[j].text=txt; cells[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    if len(t.rows)%2==0: shade(cells[j],LIGHT)
                    for p in cells[j].paragraphs:
                        for r in p.runs: r.font.size=Pt(9)
            for table_row in t.rows:
                trPr=table_row._tr.get_or_add_trPr(); cant_split=OxmlElement('w:cantSplit'); trPr.append(cant_split)
        elif kind=='figure':
            path,caption=val; d.add_picture(str(path),width=Inches(5.7)); d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
            cp=d.add_paragraph(caption); cp.alignment=WD_ALIGN_PARAGRAPH.CENTER
            for r in cp.runs: r.italic=True; r.font.size=Pt(9); r.font.color.rgb=RGBColor.from_string(GRAY)
    footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER; footer.add_run('Micromouse Q-Learning vs SAC | A*-guided | halaman ')
    fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)
    d.save(out)

def p_escape(s):
    return str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('\u2013','-').replace('\u2014','-').replace('\u2011','-')
def pdf_doc(title,subtitle,sections,out):
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='RptTitle',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=21,leading=26,textColor=colors.HexColor('#'+NAVY),alignment=TA_CENTER,spaceAfter=6))
    styles.add(ParagraphStyle(name='RptSub',parent=styles['Normal'],fontName='Helvetica-Oblique',fontSize=11,leading=14,textColor=colors.HexColor('#'+BLUE),alignment=TA_CENTER,spaceAfter=5))
    styles.add(ParagraphStyle(name='RptH',parent=styles['Heading2'],fontName='Helvetica-Bold',fontSize=13,leading=16,textColor=colors.HexColor('#'+NAVY),spaceBefore=12,spaceAfter=5,keepWithNext=True))
    styles.add(ParagraphStyle(name='RptBody',parent=styles['BodyText'],fontName='Helvetica',fontSize=9.2,leading=13,alignment=TA_LEFT,spaceAfter=6))
    styles.add(ParagraphStyle(name='RptCaption',parent=styles['BodyText'],fontName='Helvetica-Oblique',fontSize=8,leading=10,textColor=colors.HexColor('#'+GRAY),alignment=TA_CENTER,spaceAfter=7))
    story=[Spacer(1,1.2*cm),Paragraph(p_escape(title),styles['RptTitle']),Paragraph(p_escape(subtitle),styles['RptSub']),Paragraph('Rafliansyah | Micromouse | 29 November 2026',styles['RptSub']),Paragraph('Studi A*-guided Q-Learning vs SAC | Simulator kinematik | Seed training 42',styles['RptCaption']),Spacer(1,.4*cm)]
    for kind,val in sections:
        if kind=='h': story.append(Paragraph(p_escape(val),styles['RptH']))
        elif kind=='p': story.append(Paragraph(p_escape(val),styles['RptBody']))
        elif kind=='figure':
            path,cap=val; im=Image(str(path)); im._restrictSize(16.2*cm,8.5*cm); story.extend([im,Paragraph(p_escape(cap),styles['RptCaption'])])
        elif kind=='table':
            data=[[Paragraph(p_escape(c),styles['BodyText']) for c in row] for row in val]
            width=16.5*cm; cols=len(val[0]); tbl=Table(data,colWidths=[width/cols]*cols,repeatRows=1,hAlign='CENTER')
            tbl.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#'+NAVY)),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8),('LEADING',(0,0),(-1,-1),10),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#B9C5CD')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#'+LIGHT)]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)])); story.extend([tbl,Spacer(1,6)])
    def footer(canvas,doc):
        canvas.saveState(); canvas.setFont('Helvetica',8); canvas.setFillColor(colors.HexColor('#'+GRAY)); canvas.drawCentredString(A4[0]/2,1.1*cm,f'Micromouse Q-Learning vs SAC | A*-guided | {doc.page}'); canvas.restoreState()
    SimpleDocTemplate(str(out),pagesize=A4,rightMargin=2.1*cm,leftMargin=2.1*cm,topMargin=1.7*cm,bottomMargin=1.8*cm,title=title,author='Rafliansyah').build(story,onFirstPage=footer,onLaterPages=footer)

for slug,title,subtitle,sections in reports:
    docx=REPORTS/f'{slug}.docx'; pdf=REPORTS/f'{slug}.pdf'
    word_doc(title,subtitle,sections,docx); pdf_doc(title,subtitle,sections,pdf)
    print(f'{docx.name} {docx.stat().st_size}; {pdf.name} {pdf.stat().st_size}')
