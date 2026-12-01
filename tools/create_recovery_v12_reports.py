#!/usr/bin/env python3
"""Create three evidence-based Indonesian DOCX and PDF reports for v12b."""
import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/astar_guided/recovery_v12'
ANALYSIS=json.loads((BASE/'analysis/analysis_summary.json').read_text())
FIG=BASE/'analysis/figures'
REPORTS=ROOT/'reports/astar_guided/recovery_v12'
REPORTS.mkdir(parents=True,exist_ok=True)
NAVY='17324D'; BLUE='2B6888'; LIGHT='EAF1F5'; GRAY='586976'
PROTOCOL=ANALYSIS['protocol_sha256']
SACID='astar_sac_seed42_v12b_scaled_25k'
QID='q_learning_seed42_v12b_matched25k'
LOCK='sac_v12b_step25000_locked.zip'
refs=[
 'Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. Machine Learning, 8, 279-292. doi:10.1023/A:1022676722315.',
 'Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd ed.). MIT Press.',
 'Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. Proceedings of ICML, PMLR 80, 1861-1870.',
 'Tai, L., Paolo, G., & Liu, M. (2017). Virtual-to-real deep reinforcement learning: Continuous control of mobile robots for mapless navigation. Proceedings of IEEE/RSJ IROS. doi:10.1109/IROS.2017.8202134.',
 'Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A Formal Basis for the Heuristic Determination of Minimum Cost Paths. IEEE Transactions on Systems Science and Cybernetics, 4(2), 100-107. doi:10.1109/TSSC.1968.300136.'
]
ev=ANALYSIS['evaluations']; tr=ANALYSIS['training']

def H(text): return ('h',text)
def P(text): return ('p',text)
def T(rows): return ('table',rows)
def F(filename,caption): return ('figure',(FIG/filename,caption))
def refs_section(): return [H('Referensi'),*[P(f'[{i+1}] {r}') for i,r in enumerate(refs)]]

shared=[
 H('Rancangan eksperimen'),
 P('Maze berasal dari worlds/world.wbt yang sama, dengan start (-3, -3), goal (2.8, 2.8), timeout simulasi 300 detik, serta batas motor linear 0 sampai 0.23 m/s dan yaw rate -2.7 sampai 2.7 rad/s. Simulator yang dipakai bersifat kinematik; hasil tidak mengukur dinamika Webots atau robot fisik.'),
 P('Satu rute A* bersama memberi subgoal numerik. A* tidak memilih, mengganti, atau menghaluskan perintah motor. Setiap keputusan pasangan motor tetap berasal dari policy yang sedang diuji. Observasi v12b adalah 26 fitur numerik berisi bearing/jarak subgoal, kemajuan route tervalidasi, status recovery, 16 sektor LiDAR berskala dekat, dan kecepatan ternormalisasi. Tidak ada geometri maze, steering tersembunyi, DFS, ataupun aksi ahli.'),
 P('Perubahan v12a memperbaiki advancement waypoint agar atomik, tervalidasi secara fisik, dan tidak memberi bonus berulang. v12b hanya mengondisikan observasi; reward, gamma, reset training, fisika, batas aktuator dan arsitektur kebijakan dipertahankan dari v12a. Policy SAC baru dilatih 25.000 langkah dan dikunci sebelum final benchmark, held-out, dan confirmation. Ketiga set memakai 12 heading beku dari posisi awal asli; tidak dipakai memilih checkpoint.'),
 P(f'Protokol pembanding final SHA-256: {PROTOCOL}. Run SAC: {SACID}; run Q: {QID}. SAC locked checkpoint: output/astar_guided/recovery_v12/locked_policy_v12b_step25k/{LOCK}. Semua data dan konfigurasi memiliki run ID serta telemetry gzipped di repository.')]

q_sections=[
 P('Eksperimen ini mengukur Tabular Q-Learning sebagai kontrol motor dengan aproksimasi aksi numerik berhingga. Dalam protokol A*-guided v12b, Q-Learning belum mencapai goal: setiap set evaluasi menghasilkan 0/12 sukses dan 12/12 episode collision. Karena itu konfigurasi Q ini tidak memenuhi kriteria navigasi.'),
 *shared,H('Metode Tabular Q-Learning'),
 P('Tabel Q sparse menyimpan nilai untuk state numerik yang didiskretkan dan kandidat aksi numerik. Pembaruan yang digunakan adalah Q(s,a) <- Q(s,a) + alpha [r + gamma max_a Q(s_next,a) - Q(s,a)] untuk transisi non-terminal; target terminal tidak memasukkan bootstrap. Ini adalah Q-learning dengan himpunan kandidat aksi terbatas, bukan Q-learning aksi kontinu native. Kandidat tidak diberi nama sebagai primitive motor.'),
 P('Anggaran matched adalah tepat 25.000 keputusan lingkungan; run dihentikan pada batas step. Run memakai seed 42. Eksplorasi epsilon dipakai selama training, sedangkan evaluasi policy beku bersifat deterministik. Budget Q kontrak recovery membatasi 100.000 langkah, 30 menit training, dan 2 GiB RSS; eksperimen ini memakai 25.000 langkah.'),
 T([['Ukuran training','Hasil'],['Langkah / episode berakhir','25.000 / 1.356'],['Episode collision / sukses','1.356 / 0'],['State unik','24.954'],['Pasangan state-aksi dikunjungi','24.997'],['Waktu training terukur','87,567 s'],['Peak sampled process-tree RSS','133.029.888 byte'],['Progress waypoint tervalidasi maksimum','3']]),
 H('Evaluasi beku'),
 T([['Set (12 episode tiap set)','Sukses','Collision','Mean langkah','Mean lintasan'],*[ [name, f"{ev[s]['q_learning']['successes']}/12",f"{ev[s]['q_learning']['collision_episodes']}/12",f"{ev[s]['q_learning']['mean_steps']:.2f}",f"{ev[s]['q_learning']['mean_path_length']:.3f} m"] for s,name in [('benchmark','Benchmark'),('heldout','Held-out'),('confirmation','Confirmation')] ]]),
 F('q_table_growth.png','Gambar 1. Jumlah state dan pasangan state-aksi dari telemetry per langkah Q-Learning.'),
 F('training_reward.png','Gambar 2. Reward training rata-rata per 500 keputusan; kedua algoritma mendapat budget yang sama.'),
 H('Pembahasan dan batasan'),
 P('Q-Learning menabrak sangat awal pada seluruh episode training dan semua 36 episode frozen. Tabel mencatat hampir satu state baru per keputusan. Dengan demikian tabel jarang mengulang pengalaman state-action pada budget ini. Data tidak mengisolasi satu penyebab tunggal, sehingga hasil ini menunjukkan kegagalan konfigurasi dan budget yang diuji, bukan ketidakmungkinan umum Q-Learning.'),
 P('SAC yang dilatih pada protokol dan anggaran langkah sama berhasil pada seluruh frozen sets, tetapi hasil ini tidak mengubah hasil Q. Perbedaan kapasitas aproksimator dan pola eksplorasi tetap bagian dari perbandingan yang diamati. Hasil hanya berlaku untuk maze, seed, simulator, dan protokol ini.'),
 P('Provenance: source run Q pada commit 461a973; source run SAC pada commit bad38fefa89213dde6e814212ddc61b7c8dfa4e1. Headings SHA-256: benchmark e88c0df39fc2b61875468edd35db6961233eca07ab718e6955536ec2b629b1fd; held-out f76265febebd5606c8b51229bf1136fc37315b73a06f8296606b6af72024adfe; confirmation a5266658a081e7f2edd85943b8f9edf822ebfa7d2ddab027ac7ce914fa8fd8c3.'),*refs_section()]

sac_sections=[
 P('Policy SAC kontinu v12b memenuhi kriteria teknis goal-reaching pada benchmark, held-out, dan confirmation beku: 12/12 sukses serta nol collision pada tiap set. Hasil berasal dari satu checkpoint yang dikunci sebelum evaluasi final, tanpa pembaruan policy selama evaluasi.'),
 *shared,H('Metode Soft Actor-Critic'),
 P('SAC adalah actor-critic off-policy dengan objektif entropi maksimum. Actor Gaussian tersquash menghasilkan pasangan motor kontinu (v, omega); critic ganda, replay buffer, dan pembaruan gradient mengikuti implementasi Stable-Baselines3 yang dikonfigurasi untuk eksperimen. Perintah aktual tiap langkah berasal dari SAC. Training memakai seed 42 dan 25.000 keputusan lingkungan, lalu dipilih checkpoint step 25.000 berdasarkan set selection terpisah yang telah dibekukan.'),
 T([['Ukuran training','Hasil'],['Langkah lingkungan / gradient updates','25.000 / 20.000'],['Episode training berakhir','336'],['Collision / goal / timeout','328 / 7 / 1'],['Waypoint tervalidasi maksimum saat training','41'],['Waktu training terukur','510,846 s'],['Peak sampled process-tree RSS','392.462.336 byte'],['Set selection terpisah','12/12 goal; 0 collision']]),
 H('Frozen evaluation'),
 T([['Set (12 episode tiap set)','Sukses','Collision','Mean langkah','Mean lintasan'],*[ [name, f"{ev[s]['sac']['successes']}/12",f"{ev[s]['sac']['collision_episodes']}/12",f"{ev[s]['sac']['mean_steps']:.2f}",f"{ev[s]['sac']['mean_path_length']:.3f} m"] for s,name in [('benchmark','Benchmark'),('heldout','Held-out'),('confirmation','Confirmation')] ]]),
 F('frozen_successes.png','Gambar 1. Keberhasilan goal sebenarnya per set frozen; garis putus-putus menunjukkan ambang 10/12.'),
 F('sac_losses_actions.png','Gambar 2. Loss actor/critic terlog dan pasangan aksi motor SAC yang benar-benar dieksekusi.'),
 H('Hasil dan keterbatasan'),
 P('Rata-rata SAC membutuhkan sekitar 908-911 keputusan dan menempuh sekitar 15,4 m untuk mencapai goal. Seluruh keberhasilan mencapai goal asli (2.8, 2.8), bukan hanya waypoint akhir. Kriteria masing-masing set adalah minimal 10/12 keberhasilan dengan nol collision, dan hasil 12/12 tanpa collision memenuhi kriteria.'),
 P('Training sendiri tetap memiliki 328 collision episode dari 336 ending. Maka kinerja frozen policy tidak boleh disamakan dengan keselamatan saat eksplorasi training. Validasi hanya untuk simulator kinematik pada satu maze dan seed training; transfer ke Webots atau robot nyata belum diuji. Q-Learning matched 25k gagal 0/12 di tiap set; hasil negatif tersebut disajikan terpisah dan apa adanya.'),
 P('Checkpoint locked SHA-256 63ec5a21afba16008ad8d72247d2412cd4b102f5bb864539dc376134ba0e897b. Run ID '+SACID+'. Training source commit bad38fefa89213dde6e814212ddc61b7c8dfa4e1. Laporan memakai commit final artefak penelitian yang dicatat pada riwayat Git.'),*refs_section()]

comp_sections=[
 P('Studi membandingkan Tabular Q-Learning dengan aproksimasi kandidat aksi numerik dan Soft Actor-Critic dengan aksi motor kontinu. Keduanya memakai maze, route A* high-level, observasi, reward, dynamics, reset, batas aksi, dan 25.000 langkah training yang sama. Policy terpilih SAC dikunci sebelum final evaluation.'),
 *shared,H('Pertanyaan dan protokol pembandingan'),
 P('Pertanyaan penelitian: apakah SAC yang telah dilatih dengan aksi kontinu mencapai goal penuh secara collision-free di tiga set frozen, dan bagaimana hasilnya dibandingkan Q-Learning pada budget langkah training yang sama? Set selection terpisah tidak termasuk test akhir. Benchmark dan held-out berasal dari manifest protokol, confirmation menggunakan set heading baru. Semua evaluasi kembali ke posisi awal (-3, -3), mengubah hanya heading yang ditetapkan manifest, dan menguji goal (2.8, 2.8).'),
 T([['Set beku','Policy','Sukses / 12','Collision / 12','Mean langkah','Mean lintasan'],*[ [name,alg,f"{ev[s][a]['successes']}/12",f"{ev[s][a]['collision_episodes']}/12",f"{ev[s][a]['mean_steps']:.1f}",f"{ev[s][a]['mean_path_length']:.3f} m"] for s,name in [('benchmark','Benchmark'),('heldout','Held-out'),('confirmation','Confirmation')] for a,alg in [('q_learning','Q-Learning'),('sac','SAC')] ]]),
 F('frozen_successes.png','Gambar 1. Jumlah sukses frozen; ambang penerimaan SAC ialah sedikitnya 10/12 dan nol collision per set.'),
 F('frozen_steps_path.png','Gambar 2. Mean keputusan hingga terminal dan jarak lintasan untuk tiga set beku.'),
 F('action_distributions.png','Gambar 3. Distribusi pasangan aksi motor yang dieksekusi selama training matched.'),
 H('Interpretasi'),
 P('SAC mencapai 36/36 goal dengan 0 collision pada ketiga set final. Tiap set melampaui ambang acceptance 10/12. Hasil ini konsisten dengan 12/12 selection success, tetapi set final tetap dibekukan dan tidak digunakan untuk mengganti policy. Ini merupakan keberhasilan terverifikasi pada protokol kinematik A*-guided v12b.'),
 P('Q-Learning mendapat 0/36 sukses dan 36/36 collision. Episode collision Q sangat dini; mean path sekitar 0,15-0,19 m. Karena itu metrik jarak/kecepatan episode Q tidak menunjukkan efisiensi. Tabel Q menyimpan 24.954 state unik dan 24.997 pasangan state-action setelah 25k langkah, sedangkan SAC menggunakan function approximation. Hasil tidak menyatakan bahwa Q secara umum tidak mampu, hanya bahwa implementasi sparse dan budget ini gagal pada tugas ini.'),
 P('Perbedaan hasil mencakup representasi policy dan eksplorasi, bukan semata aksi kontinu versus diskret. Satu seed dan satu maze membatasi generalisasi. SAC mengalami banyak collision selama training, dan simulator tidak memasukkan semua efek Webots, sensor fisik, maupun hardware.'),
 H('Jejak artefak dan reproduksibilitas'),
 P(f'Protokol final SHA-256 {PROTOCOL}. Run SAC {SACID} (25.000 langkah); run Q {QID} (25.000 langkah). SAC checkpoint SHA-256 63ec5a21afba16008ad8d72247d2412cd4b102f5bb864539dc376134ba0e897b. Heading hashes: benchmark e88c0df39fc2b61875468edd35db6961233eca07ab718e6955536ec2b629b1fd; held-out f76265febebd5606c8b51229bf1136fc37315b73a06f8296606b6af72024adfe; confirmation a5266658a081e7f2edd85943b8f9edf822ebfa7d2ddab027ac7ce914fa8fd8c3.'),
 P('Video bukti yang dibangun dari telemetry: output/astar_guided/recovery_v12/videos/evaluation_side_by_side.mp4 dan trajectory_comparison.mp4. Manifest SHA sumber dan sampling tersimpan pada analysis_summary.json. Referensi selengkapnya di bawah.'),*refs_section()]

reports=[('q_learning','Eksperimen Tabular Q-Learning','Kontrol motor dengan kandidat aksi numerik pada navigasi A*-guided',q_sections),
 ('sac','Soft Actor-Critic','Kontrol motor kontinu dan evaluasi goal-reaching frozen',sac_sections),
 ('comparative_analysis','Analisis Komparatif Q-Learning vs SAC','Budget matched 25k dan evaluasi tiga set original-start',comp_sections)]

def shade(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)
def word_doc(title,subtitle,sections,out):
    d=Document(); sec=d.sections[0]; sec.top_margin=Inches(.72); sec.bottom_margin=Inches(.68); sec.left_margin=Inches(.78); sec.right_margin=Inches(.78)
    normal=d.styles['Normal']; normal.font.name='Arial'; normal.font.size=Pt(9.5); normal.font.color.rgb=RGBColor.from_string('202B33'); normal.paragraph_format.space_after=Pt(5)
    for n in ('Heading 1','Heading 2'):
        st=d.styles[n]; st.font.name='Arial'; st.font.bold=True; st.font.color.rgb=RGBColor.from_string(NAVY); st.font.size=Pt(14 if n=='Heading 1' else 11)
    p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(35)
    r=p.add_run(title); r.bold=True; r.font.name='Arial'; r.font.size=Pt(21); r.font.color.rgb=RGBColor.from_string(NAVY)
    p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(subtitle); r.italic=True; r.font.size=Pt(11); r.font.color.rgb=RGBColor.from_string(BLUE)
    p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run('Rafliansyah | Micromouse | 1 Desember 2026').font.size=Pt(10)
    p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run('A*-guided navigation | Simulator kinematik | Training seed 42').font.size=Pt(9)
    for kind,val in sections:
        if kind=='h': d.add_heading(val,level=1)
        elif kind=='p': d.add_paragraph(val)
        elif kind=='figure':
            image,caption=val; p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(str(image),width=Inches(5.8))
            p=d.add_paragraph(caption); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs: r.italic=True; r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(GRAY)
        elif kind=='table':
            table=d.add_table(rows=1,cols=len(val[0])); table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.style='Table Grid'
            for j,x in enumerate(val[0]): table.rows[0].cells[j].text=x; shade(table.rows[0].cells[j],NAVY)
            for cell in table.rows[0].cells:
                for p in cell.paragraphs:
                    for r in p.runs: r.bold=True; r.font.color.rgb=RGBColor(255,255,255); r.font.size=Pt(8)
            for row in val[1:]:
                cells=table.add_row().cells
                for j,x in enumerate(row):
                    cells[j].text=str(x); cells[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    if len(table.rows)%2==0: shade(cells[j],LIGHT)
                    for p in cells[j].paragraphs:
                        for r in p.runs: r.font.size=Pt(8)
            for row in table.rows: row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER; footer.add_run('Micromouse Q-Learning vs SAC | A*-guided v12b | ')
    fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)
    d.core_properties.author='Rafliansyah'; d.core_properties.title=title; d.save(out)

def esc(s): return str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('\u2013','-').replace('\u2014','-').replace('\u2011','-')
def pdf_doc(title,subtitle,sections,out):
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name='Title2',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=20,leading=24,textColor=colors.HexColor('#'+NAVY),alignment=TA_CENTER,spaceAfter=8))
    styles.add(ParagraphStyle(name='Sub2',parent=styles['Normal'],fontName='Helvetica-Oblique',fontSize=10,leading=13,textColor=colors.HexColor('#'+BLUE),alignment=TA_CENTER,spaceAfter=5))
    styles.add(ParagraphStyle(name='H2x',parent=styles['Heading2'],fontName='Helvetica-Bold',fontSize=13,leading=16,textColor=colors.HexColor('#'+NAVY),spaceBefore=10,spaceAfter=5,keepWithNext=True))
    styles.add(ParagraphStyle(name='Body2',parent=styles['BodyText'],fontName='Helvetica',fontSize=8.8,leading=12,alignment=TA_LEFT,spaceAfter=6))
    styles.add(ParagraphStyle(name='Cap2',parent=styles['BodyText'],fontName='Helvetica-Oblique',fontSize=7.7,leading=9.5,textColor=colors.HexColor('#'+GRAY),alignment=TA_CENTER,spaceAfter=6))
    story=[Spacer(1,1.1*cm),Paragraph(esc(title),styles['Title2']),Paragraph(esc(subtitle),styles['Sub2']),Paragraph('Rafliansyah | Micromouse | 1 Desember 2026',styles['Sub2']),Paragraph('A*-guided navigation | Simulator kinematik | Training seed 42',styles['Cap2']),Spacer(1,.35*cm)]
    for kind,val in sections:
        if kind=='h':
            if val in ('Evaluasi beku','Frozen evaluation'): story.append(PageBreak())
            story.append(Paragraph(esc(val),styles['H2x']))
        elif kind=='p': story.append(Paragraph(esc(val),styles['Body2']))
        elif kind=='figure':
            im=Image(str(val[0])); im._restrictSize(16.3*cm,8.6*cm); story.extend([im,Paragraph(esc(val[1]),styles['Cap2'])])
        elif kind=='table':
            data=[[Paragraph(esc(c),styles['Body2']) for c in row] for row in val]
            tbl=Table(data,colWidths=[16.5*cm/len(val[0])]*len(val[0]),repeatRows=1,hAlign='CENTER')
            tbl.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#'+NAVY)),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#B9C5CD')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#'+LIGHT)]),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)])); story.append(KeepTogether([tbl,Spacer(1,5)]))
    def footer(canvas,doc):
        canvas.saveState(); canvas.setFont('Helvetica',7.5); canvas.setFillColor(colors.HexColor('#'+GRAY)); canvas.drawCentredString(A4[0]/2,1.0*cm,f'Micromouse Q-Learning vs SAC | A*-guided v12b | {doc.page}'); canvas.restoreState()
    SimpleDocTemplate(str(out),pagesize=A4,rightMargin=2.0*cm,leftMargin=2.0*cm,topMargin=1.7*cm,bottomMargin=1.7*cm,title=title,author='Rafliansyah').build(story,onFirstPage=footer,onLaterPages=footer)

for slug,title,subtitle,sections in reports:
    docx=REPORTS/f'{slug}.docx'; pdf=REPORTS/f'{slug}.pdf'
    word_doc(title,subtitle,sections,docx); pdf_doc(title,subtitle,sections,pdf)
    print(f'{docx.name} {docx.stat().st_size} bytes | {pdf.name} {pdf.stat().st_size} bytes')
