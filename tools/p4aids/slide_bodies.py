"""Render the body of each content slide as one PNG in the deck's style.

The slide frame (breadcrumb, title, page number, presenter) stays as editable
Canva text; this script draws what goes under the title: rounded boxes with
a coloured border, figures and tables. Body size is 1760x820 (drawn at 2x).
Example:
    python tools/p4aids/slide_bodies.py
"""
import os.path as osp

from PIL import Image, ImageDraw, ImageFont

import wider_io as C

S = 2  # supersampling
K = 1.2  # global text scale
W, H = 1760, 820
FONT_DIR = 'C:/Windows/Fonts'
F_REG = osp.join(FONT_DIR, 'arial.ttf')
F_BOLD = osp.join(FONT_DIR, 'arialbd.ttf')
F_IT = osp.join(FONT_DIR, 'ariali.ttf')
NAVY = '#0D2F6E'
INK = '#1F2D3D'
GREY = '#4A5568'
COL = dict(blue='#2E75B6', green='#16A085', orange='#E08A1E', red='#E05252',
           purple='#8E7CC3', navy='#0D2F6E')
SL = osp.join(C.ROOT, 'results', 'p4aids_slides')
FIG = osp.join(C.ROOT, 'report', 'figures')
OUT = osp.join(SL, 'bodies')


def font(size, bold=False, italic=False):
    path = F_BOLD if bold else (F_IT if italic else F_REG)
    return ImageFont.truetype(path, int(size * S))


def wrap(draw, text, fnt, width):
    lines = []
    for para in text.split('\n'):
        words, cur = para.split(' '), ''
        for w in words:
            t = (cur + ' ' + w).strip()
            if draw.textlength(t, font=fnt) <= width * S:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


class Body:
    def __init__(self):
        self.im = Image.new('RGBA', (W * S, H * S), (255, 255, 255, 0))
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, w, text, size=26, bold=False, italic=False,
             color=INK, align='left', lh=1.35):
        size = size * K
        fnt = font(size, bold, italic)
        yy = y * S
        for line in wrap(self.d, text, fnt, w):
            tw = self.d.textlength(line, font=fnt)
            xx = x * S + (w * S - tw) / 2 if align == 'center' else x * S
            self.d.text((xx, yy), line, font=fnt, fill=color)
            yy += size * lh * S
        return yy / S

    def box(self, x, y, w, h, color='blue', title=None, body=None, size=26,
            title_size=30, align='left', fill='#FFFFFF', pad=28):
        c = COL.get(color, color)
        self.d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S],
                                 radius=26 * S, fill=fill, outline=c,
                                 width=3 * S)
        yy = y + pad
        if title:
            yy = self.text(x + pad, yy, w - 2 * pad, title, title_size, True,
                           color=c, align=align) + 8
        if body:
            self.text(x + pad, yy, w - 2 * pad, body, size, color=INK,
                      align=align)

    def stat(self, x, y, w, h, value, label, color='blue'):
        c = COL[color]
        self.d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S],
                                 radius=26 * S, fill='#F4F8FD', outline=c,
                                 width=3 * S)
        self.text(x, y + 22, w, value, 50, True, color=c, align='center')
        self.text(x + 16, y + 94, w - 32, label, 24, color=GREY,
                  align='center')

    def image(self, path, x, y, w=None, h=None, caption=None):
        img = Image.open(path).convert('RGBA')
        ar = img.width / img.height
        if w and h:  # fit inside the box, centred
            if w / h > ar:
                nw, nh = h * ar, h
            else:
                nw, nh = w, w / ar
            x, y = x + (w - nw) / 2, y + (h - nh) / 2
            w, h = nw, nh
        elif w:
            h = w / ar
        else:
            w = h * ar
        img = img.resize((int(w * S), int(h * S)), Image.LANCZOS)
        self.im.alpha_composite(img, (int(x * S), int(y * S)))
        if caption:
            self.text(x, y + h + 6, w, caption, 20, italic=True, color=GREY,
                      align='center')
        return x, y, w, h

    def save(self, name):
        out = self.im.resize((W * 2, H * 2), Image.LANCZOS)
        out.save(osp.join(OUT, f'{name}.png'))
        print('wrote', name)


def p(*parts):
    return osp.join(SL, *parts)


def main():
    C.ensure_dir(OUT)

    b = Body()  # 4: problem and research questions
    b.box(0, 0, 1760, 250, 'blue', 'Bài toán',
          'Đầu vào: một ảnh RGB bất kỳ.   Đầu ra: hộp bao (x1, y1, x2, y2) '
          'và điểm tin cậy cho mỗi khuôn mặt.\nYêu cầu: chạy thời gian thực '
          'trên GPU phổ thông, nhạy với khuôn mặt nhỏ, mờ, bị che.', 30, 34)
    for i, (c, t, s) in enumerate((
            ('orange', 'RQ1 · Biến thể nào tốt nhất?',
             'Cùng 80 epoch, baseline, SE hay V26 phát hiện tốt nhất, và chi '
             'phí suy luận của chúng khác nhau thế nào?'),
            ('green', 'RQ2 · Mô hình nhìn vào đâu?',
             'Mô hình dựa vào vùng ảnh nào khi phát hiện một khuôn mặt, và vì '
             'sao cách gán nhãn STAL giúp khuôn mặt nhỏ?'),
            ('purple', 'RQ3 · Mô hình bỏ sót gì?',
             'Khuôn mặt nào bị bỏ sót: nhỏ, mờ, bị che hay nghiêng?'))):
        b.box(i * 600, 290, 560, 330, c, t, s, 29, 33)
    b.box(0, 660, 1760, 160, '#8A97A3',
          None, 'Phạm vi: huấn luyện 80 epoch (bài báo gốc: 640), mỗi biến '
          'thể chạy một lần; đánh giá trên tập validation vì nhãn tập test '
          'WIDER FACE không công khai.', 28, fill='#F7F9FC')
    b.save('s04_problem')

    b = Body()  # 5: WIDER FACE
    b.image(osp.join(FIG, 'wider_preview.png'), 0, 0, 1060, 560,
            'Ảnh mẫu WIDER FACE. Nguồn: trang WIDER FACE')
    for i, (v, lab, c) in enumerate((('32.203', 'ảnh', 'blue'),
                                     ('393.703', 'khuôn mặt gán nhãn', 'green'),
                                     ('61', 'loại sự kiện', 'orange'),
                                     ('40/10/50', 'train / val / test (%)',
                                      'purple'))):
        b.stat(1110 + (i % 2) * 330, (i // 2) * 200, 310, 175, v, lab, c)
    b.box(1110, 410, 650, 190, 'navy', 'Ba nhóm độ khó (tập val)',
          'Easy / Medium / Hard: 7.211 / 13.319 / 31.958 khuôn mặt', 26, 28)
    b.box(0, 640, 1760, 180, 'blue', 'Nhãn của mỗi khuôn mặt',
          'Hộp bao (x, y, w, h) và 6 thuộc tính: độ mờ, biểu cảm, chiếu sáng, '
          'hợp lệ, che khuất, tư thế. Đánh giá bằng AP với IoU 0,5.', 28, 30)
    b.save('s05_wider')

    b = Body()  # 6: EDA
    b.image(p('eda', 'eda_sizes.png'), 0, 0, 1100, 560)
    for i, (c, t, s) in enumerate((
            ('red', 'Khuôn mặt rất nhỏ',
             '46% khuôn mặt < 16 px; trung vị chỉ 17,9 px'),
            ('orange', 'Mật độ chênh lệch lớn',
             '35% ảnh chỉ có 1 mặt; ảnh đông nhất có 1.968 mặt'),
            ('green', 'Nhiều yếu tố gây khó',
             '60% mờ nặng, 40% bị che; train và val cùng phân phối'))):
        b.box(1140, i * 190, 620, 170, c, t, s, 26, 29)
    b.box(0, 640, 1760, 180, 'navy', 'Hệ quả cho mô hình',
          'Cần anchor nhỏ (16 px ở stride 8), cần tăng cường để có thêm '
          'khuôn mặt nhỏ, và cần cách gán nhãn không bỏ sót khuôn mặt nhỏ.',
          28, 30)
    b.save('s06_eda')

    b = Body()  # 7: preprocessing
    b.image(p('eda', 'augmentation.png'), 0, 0, 1760, 400)
    steps = (('1 · Cắt vuông', 'cạnh = cạnh ngắn × 0,3 … 2,0'),
             ('2 · Resize', 'về 640 × 640'),
             ('3 · Lật ngang', 'xác suất 0,5'),
             ('4 · Méo màu', 'độ sáng, tương phản, bão hòa, sắc độ'),
             ('5 · Chuẩn hóa', 'BGR → RGB, (x − 127,5) / 128'))
    cols = ['blue', 'green', 'orange', 'purple', 'red']
    for i, (t, s) in enumerate(steps):
        b.box(i * 356, 430, 336, 220, cols[i], t, s, 25, 28)
    b.box(0, 680, 1760, 140, '#8A97A3', None,
          'Nhãn: chuyển sang định dạng labelv2; hộp không hợp lệ hoặc kích '
          'thước 0 gắn cờ ignore.   Suy luận: thu ảnh vào khung 640 giữ tỉ '
          'lệ, đệm 0, rồi chuẩn hóa.', 27, fill='#F7F9FC')
    b.save('s07_prep')

    b = Body()  # 9: SCRFD-10G
    flow = (('blue', 'Backbone · ResNetV1e',
             'BasicBlock (3, 4, 2, 3), số kênh 56 / 88 / 88 / 224'),
            ('green', 'Neck · PAFPN', '3 đầu ra 56 kênh ở stride 8, 16, 32'),
            ('orange', 'Head dùng chung 3 mức',
             '3 conv 80 kênh + GroupNorm; 2 anchor vuông mỗi vị trí: '
             '16·32 / 64·128 / 256·512 px'),
            ('purple', 'Huấn luyện',
             'Quality Focal Loss + DIoU; gán nhãn ATSS; SGD lr 0,01, giảm lr '
             'ở epoch 55 và 68'))
    for i, (c, t, s) in enumerate(flow):
        b.box(0, i * 205, 980, 185, c, t, s, 26, 30)
    b.image(osp.join(FIG, 'scrfd_tradeoff.png'), 1030, 0, 730, 560,
            'AP (Hard) theo FLOPs. Nguồn: Guo và cộng sự, ICLR 2022')
    b.stat(1030, 640, 350, 175, '3,86 M', 'tham số', 'blue')
    b.stat(1410, 640, 350, 175, '13,3 G', 'FLOPs ở 640 × 640', 'green')
    b.save('s09_scrfd')

    b = Body()  # 10: SE and V26
    b.box(0, 0, 560, 820, 'orange', 'Biến thể SE', None)
    b.image(osp.join(FIG, 'se_block.png'), 40, 80, 480, 430)
    b.text(28, 530, 504, 'Thêm khối Squeeze-and-Excitation vào cuối mỗi '
           'BasicBlock: GAP → FC (r = 16) → ReLU → FC → sigmoid → nhân lại '
           'theo kênh. Thêm 0,03 M tham số.', 25)
    v26 = (('blue', 'STAL', 'Mặt < 16×16 có ít hơn 3 anchor dương → gán thêm '
            'anchor gần tâm nhất cho đủ 3'),
           ('green', 'ProgLoss', 'Loss hộp × (1 + 0,5(1 − t)), loss phân loại '
            '× (1 + 0,5t): đầu ưu tiên định vị, cuối ưu tiên điểm'),
           ('purple', 'CIoU thay DIoU', 'Phạt thêm chênh lệch tỉ lệ khung '
            'hình giữa hộp dự đoán và nhãn'),
           ('red', 'Learning rate schedule', 'Warm-up 1.500 bước rồi giảm theo '
            'cosine xuống 1% lr ban đầu'))
    b.text(600, 0, 1160, 'Biến thể V26: đổi 4 thành phần huấn luyện', 32,
           True, color=NAVY)
    for i, (c, t, s) in enumerate(v26):
        b.box(600 + (i % 2) * 590, 60 + (i // 2) * 290, 570, 270, c, t, s, 26,
              30)
    b.box(600, 660, 1160, 160, 'navy', None,
          'V26 giữ nguyên kiến trúc baseline → cùng số tham số, FLOPs và độ '
          'trễ. Mọi khác biệt đến từ cách huấn luyện.', 28, fill='#F4F8FD')
    b.save('s10_variants')

    b = Body()  # 12: setup
    for i, (c, t, s) in enumerate((
            ('blue', 'Huấn luyện',
             '80 epoch, batch 16, SGD lr 0,01\nMỗi biến thể chạy 1 lần trên '
             'RTX 5090 dùng chung\nmAP trên val ghi lên W&B mỗi 10 epoch'),
            ('green', 'Đánh giá',
             'mAP kiểu VOC trên mọi khuôn mặt hợp lệ (so 3 biến thể)\nAP theo '
             'giao thức WIDER: Easy / Medium / Hard (V26, 8 checkpoint)\nSuy '
             'luận 640, ngưỡng điểm 0,02, NMS IoU 0,45'),
            ('orange', 'Chi phí',
             'Tham số và FLOPs ở 640 × 640\nĐộ trễ trên RTX 3050 Laptop, '
             'batch 1, đo xen kẽ 3 biến thể trong 5 vòng'))):
        b.box(i * 600, 0, 560, 520, c, t, s, 27, 34)
    b.box(0, 560, 1760, 260, 'purple', 'Kiểm tra tái lập',
          'Từ checkpoint V26 epoch 80, mAP tính lại = 0,6698 (W&B: 0,6697), '
          'recall = 0,7470 (W&B: 0,747).\nBộ tính AP viết lại dạng vector '
          'cho kết quả trùng khớp 100% với mã đánh giá gốc trên 900 lượt '
          'ảnh.', 28, 32)
    b.save('s12_setup')

    b = Body()  # 13: three variants
    b.image(p('tables', 'variants.png'), 0, 0, 1000, 420)
    b.image(osp.join(FIG, 'train_map.png'), 1040, 0, 720, 420,
            'mAP trên val trong quá trình huấn luyện (W&B)')
    for i, (c, t, s) in enumerate((
            ('green', 'V26 tốt nhất',
             '+0,043 mAP, +0,05 recall so với baseline; dẫn đầu ở mọi lần '
             'đánh giá'),
            ('orange', 'SE không cải thiện',
             'Thấp hơn baseline 0,003 mAP và chậm hơn 38% dù FLOPs gần như '
             'không đổi'),
            ('red', 'Không phải overfitting',
             'Loss train khác hàm (CIoU, ProgLoss) nên không so được; cả 3 '
             'đường mAP vẫn đang tăng'))):
        b.box(i * 600, 500, 560, 320, c, t, s, 26, 31)
    b.save('s13_compare')

    b = Body()  # 14: WIDER AP
    b.image(p('tables', 'wider.png'), 0, 0, 1000, 380)
    b.image(p('eval', 'v26_ap_by_epoch.png'), 1040, 0, 720, 520)
    b.box(0, 420, 1000, 190, 'blue', 'So với SCRFD-10G gốc',
          'Sau 80 epoch (1/8 thời gian), V26 thấp hơn khoảng 3 điểm AP ở '
          'cả 3 nhóm; suy luận ở 960 đã vượt AP Hard của bản gốc.', 26, 30)
    b.box(0, 640, 1760, 180, 'green', 'AP theo epoch',
          'Easy và Medium gần bão hòa từ epoch 20; Hard tăng đều 0,52 → 0,80 '
          'và vẫn còn tăng: khuôn mặt nhỏ là phần cần nhiều epoch nhất.',
          27, 30)
    b.save('s14_wider_ap')

    b = Body()  # 15: inference settings
    b.image(p('tables', 'infer.png'), 0, 0, 1000, 600)
    for i, (c, t, s) in enumerate((
            ('green', 'Độ phân giải là núm chỉnh chính',
             '960: AP Hard 0,799 → 0,857 (+5,8 điểm) mà chỉ thêm ~2 ms'),
            ('orange', '1280: tăng thêm ít, chậm gấp đôi',
             'Hard 0,869 nhưng 38 ms; Easy giảm nhẹ (−1,4 điểm)'),
            ('blue', 'NMS ít ảnh hưởng',
             'IoU 0,30–0,60 thay đổi AP ≤ 0,005 → giữ 0,45'))):
        b.box(1040, i * 210, 720, 190, c, t, s, 26, 29)
    b.box(0, 660, 1760, 160, 'navy', None,
          'Khuyến nghị: ứng dụng cần bắt khuôn mặt nhỏ (đám đông, camera '
          'giám sát) nên suy luận ở 960.', 30, fill='#F4F8FD')
    b.save('s15_infer')

    b = Body()  # 17: STAL
    b.image(p('assigner', 'assigner_by_size.png'), 0, 0, 1180, 560)
    for i, (c, t, s) in enumerate((
            ('red', 'ATSS (baseline)',
             '50% khuôn mặt < 8 px không có anchor dương nào'),
            ('orange', 'Tính trên toàn bộ',
             '13,4% khuôn mặt bị bỏ qua hoàn toàn khi huấn luyện'),
            ('green', 'STAL (V26)',
             'Mọi mặt < 16 px có ≥ 3 anchor dương; tổng mẫu dương +29%'))):
        b.box(1220, i * 190, 540, 170, c, t, s, 25, 29)
    b.box(0, 620, 1760, 200, '#8A97A3', None,
          'Cách đo: chạy cả hai bộ gán nhãn trên 11.061 khuôn mặt (1.500 ảnh '
          'val), đặt lên ảnh 640 × 640 bằng đúng phép cắt và resize lúc huấn '
          'luyện. Chỉ cần tọa độ hộp, không cần mô hình.', 27,
          fill='#F7F9FC')
    b.save('s17_stal')

    b = Body()  # 18: FPN levels
    b.image(p('errors', 'v26_e80_level_by_size.png'), 0, 0, 760, 400)
    b.image(p('explain', 'v26_e80_gradcam_levels.png'), 790, 0, 970, 780,
            'Grad-CAM trên 3 mức FPN cho các phát hiện tự tin')
    b.box(0, 420, 760, 400, 'blue', 'Mỗi mức một dải kích thước',
          'stride 8: mọi mặt < 32 px\nstride 16: mặt 64–128 px\nstride 32: '
          'mặt ≥ 256 px\n→ khớp anchor 16·32 / 64·128 / 256·512\n85% mặt '
          'được phát hiện đến từ stride 8', 26, 29)
    b.save('s18_fpn')

    b = Body()  # 19: one detection
    b.image(p('explain', 'v26_e80_single_detection.png'), 0, 0, 1060, 820)
    for i, (c, t, s) in enumerate((
            ('red', 'Grad-CAM', 'Lấy trung bình gradient trên toàn bản đồ → '
             'không biết khuôn mặt nào, hay sáng ở mặt khác'),
            ('green', 'HiResCAM', 'Gradient × activation tại từng vị trí → '
             'giữ được thông tin vị trí'),
            ('blue', 'Che khuất', 'Trượt ô xám quanh mặt, đo mức giảm điểm → '
             'chuẩn tham chiếu, nhưng chậm hơn hàng trăm lần'))):
        b.box(1100, i * 280, 660, 260, c, t, s, 26, 31)
    b.save('s19_single')

    b = Body()  # 20: pointing game
    b.image(p('tables', 'pointing.png'), 0, 0, 980, 600)
    for i, (c, t, s) in enumerate((
            ('green', 'Mô hình nhìn đúng chỗ',
             '99% phát hiện có điểm quan trọng nhất nằm trong hộp (ngẫu '
             'nhiên: 4%)'),
            ('red', 'Grad-CAM không đáng tin',
             'Chỉ đúng 46%, và 26% với khuôn mặt nhỏ ở stride 8'),
            ('blue', 'HiResCAM ≈ che khuất',
             'Cùng độ chính xác mà chỉ cần 1 lần lan truyền ngược'))):
        b.box(1020, i * 210, 740, 190, c, t, s, 26, 29)
    b.box(0, 660, 1760, 160, '#8A97A3', None,
          'Pointing game: 300 phát hiện ngẫu nhiên (điểm ≥ 0,5, mỗi ảnh một '
          'phát hiện); đúng nếu điểm cực đại của bản đồ rơi vào hộp.', 27,
          fill='#F7F9FC')
    b.save('s20_pointing')

    b = Body()  # 22: size and threshold
    b.image(p('errors', 'v26_e80_recall_by_size.png'), 0, 0, 900, 600)
    b.image(p('tables', 'thresholds.png'), 960, 0, 800, 600)
    b.box(0, 640, 860, 180, 'red', 'Kích thước quyết định gần như tất cả',
          'Trên ảnh 640: < 8 px: 0,15 · 8–16 px: 0,58 · ≥ 32 px: ≈ 0,9', 26,
          28)
    b.box(900, 640, 860, 180, 'blue', 'Chọn ngưỡng điểm',
          '0,5: precision 0,95, recall 0,52. Hạ xuống 0,3: recall +13 điểm '
          'nhưng số dự đoán sai tăng 8 lần.', 26, 28)
    b.save('s22_size')

    b = Body()  # 23: attributes
    b.image(p('errors', 'v26_e80_recall_attr_by_size.png'), 0, 0, 1760, 600)
    for i, (c, t, s) in enumerate((
            ('red', 'Che khuất gây hại thật',
             'Mặt 40–80 px: 0,94 → 0,76 → 0,51 (không / một phần / nhiều)'),
            ('orange', 'Tư thế bất thường',
             'Giảm 33–49 điểm recall ở mọi cỡ từ 20 px'),
            ('green', 'Độ mờ chủ yếu do kích thước',
             'Dưới 20 px, mặt rõ và mờ nặng có recall như nhau'))):
        b.box(i * 600, 630, 560, 190, c, t, s, 25, 28)
    b.save('s23_attr')

    b = Body()  # 25: conclusion
    for i, (c, t, s) in enumerate((
            ('blue', 'RQ1 · V26 là biến thể tốt nhất',
             '+0,043 mAP so với baseline, cùng chi phí; SE không giúp. AP '
             'Easy / Medium / Hard = 0,919 / 0,906 / 0,799; 960 → Hard 0,857.'),
            ('green', 'RQ2 · STAL sửa một lỗ hổng cụ thể',
             'ATSS bỏ 13,4% khuôn mặt nhỏ khỏi việc học; STAL đưa về 0. Mô '
             'hình dựa vào chính vùng khuôn mặt (99%).'),
            ('orange', 'RQ3 · Kích thước là nguyên nhân lỗi chính',
             'Recall 0,15 với mặt < 8 px. Cùng kích thước, che khuất và '
             'nghiêng vẫn gây hại; độ mờ phần lớn do kích thước.'),
            ('purple', 'Bài học phương pháp',
             'Loss của các hàm khác nhau không so được; Grad-CAM cần kiểm '
             'chứng; FLOPs không phản ánh đủ tốc độ thực tế.'))):
        b.box((i % 2) * 900, (i // 2) * 420, 860, 390, c, t, s, 32, 34)
    b.save('s25_conclusion')

    b = Body()  # 26: limitations and future work
    b.box(0, 0, 860, 820, 'red', 'Hạn chế',
          '• 80 epoch (gốc: 640), mỗi biến thể 1 seed → không có khoảng tin '
          'cậy\n• V26 đổi 4 thành phần cùng lúc → chưa tách được đóng góp '
          'từng phần\n• Chỉ còn checkpoint V26; baseline và SE chỉ có số '
          'liệu W&B\n• Đánh giá trên val (nhãn test không công khai)\n• '
          'Bản đồ giải thích là xấp xỉ', 31, 36)
    b.box(900, 0, 860, 820, 'green', 'Hướng phát triển',
          '• Ablation từng thành phần V26 (bắt đầu từ STAL), ≥ 3 seed\n• '
          'Huấn luyện lâu hơn, lưu checkpoint mọi biến thể\n• Tăng cường '
          'bằng che khuất ngẫu nhiên và xoay cho mặt bị che, nghiêng\n• Suy '
          'luận đa tỉ lệ hoặc chia ô cho ảnh đám đông\n• Xuất ONNX, đo trên '
          'thiết bị biên', 31, 36)
    b.save('s26_limits')


if __name__ == '__main__':
    main()
