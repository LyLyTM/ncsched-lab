# ncsched-lab — Xếp lịch trực tuyến không biết trước thời lượng, có ràng buộc dịch vụ dài hạn

Mô phỏng chính xác (thư viện chuẩn Python, `Fraction`) cho bài toán trong
abstract arXiv:2612.36838, *Tight Competitive Ratios for Non-Clairvoyant
Online Scheduling with Long-Term Service Constraints* (Aleksandr E. Lyakh,
nộp 22/12/2026). Chỉ abstract được đọc, nên mô hình dưới đây là **tái dựng
tường minh**, không phải tái lập chứng minh hay các hằng số của bài báo
(5/3 → 3/2 tại allowance 1/7 cho job dài tối đa 2 slot; 7/4 → 3/2 tại 1/5
cho tối đa 3 slot — khẳng định tác giả công bố, chưa tái lập).

## Mô hình tái dựng

- 5 bộ xử lý giống nhau, slot rời rạc, không preempt.
- Job hẹp cần 2 bộ xử lý trong 1 slot hoặc `L ∈ {2, 3}` slot; thời lượng
  ẩn khi job đến, chỉ lộ ra khi job còn chạy sau slot đầu tiên.
- Job rộng cần 3 bộ xử lý trong 1 slot.
- Flow time = slot hoàn thành − slot đến; tổng flow bằng tổng theo slot
  của số job đã đến chưa xong.
- Job rộng "muộn" nếu bắt đầu sau slot đến. Allowance `alpha` giới hạn
  số job rộng muộn ≤ `alpha ×` tổng số job rộng.
- OPT offline biết mọi thời lượng và lượt đến; mặc định OPT không bị ràng
  buộc allowance (mẫu số mạnh hơn), scheduler online phải tôn trọng nó.
- Giới hạn burst tái dựng: mỗi slot tối đa 2 job hẹp, hoặc 1 job rộng,
  hoặc 1 hẹp + 1 rộng. Ràng buộc đến (arrival constraints) thật của bài
  báo không có trong abstract — và kết quả dưới đây cho thấy chúng là
  chi tiết chịu lực.

## Công cụ

- `offline_optimum`: DP chính xác theo (hậu tố lượt đến, hàng đợi, đang
  chạy, số muộn), chia sẻ bài toán con theo hậu tố để liệt kê toàn bộ
  horizon khả thi; `offline_bruteforce` là oracle độc lập trên từng job
  phân biệt được để đối chiếu.
- Chính sách online: `greedy-pair` (job rộng trước, lấp mọi cặp trống),
  `reserve-3` (không để job hẹp hạ số bộ xử lý trống xuống dưới 3 khi
  chưa có job rộng chờ), `single-narrow`, `reserve-aged{1,2}` và
  `reserve-q{3,4}` (phá reserve khi job hẹp chờ đủ lâu / hàng đợi đủ
  dài), `credit-alpha` (dự trữ credit trước khi bắt đầu cặp có khả năng
  chặn: cặp tốn 1 credit trả trước, mỗi job rộng đúng giờ cộng
  `alpha/(1-alpha)` credit).
- `adaptive_game`: minimax chính xác chống đối thủ thích ứng — mỗi slot
  đối thủ chọn lượt đến, scheduler chọn job bắt đầu, đối thủ lộ thời
  lượng của job hẹp vừa bắt đầu; payoff là flow online / flow OPT của
  dãy đã thực hiện, lá vi phạm allowance là không khả thi.

## Phát hiện chính (số đo của lab, không phải của bài báo)

- **Thế lưỡng nan chuẩn**: 2 job hẹp dài + job rộng slot sau, `L=2`:
  bắt đầu cả cặp cho flow 6 nhưng job rộng muộn; giữ reserve cho flow 7
  đúng giờ, và OPT không ràng buộc cũng chọn cặp muộn (6) trong khi OPT
  allowance-0 phải trả 7. Với `L=3` cặp cho flow 9 muộn, còn bắt đầu một
  job cho flow 9 đúng giờ — cặp bị trội hoàn toàn ở nhánh này, OPT đạt 9
  không muộn.
- **Reserve thuần sụp đổ khi job rộng không bao giờ đến**: liệt kê toàn
  bộ dãy đến horizon 4 (6.560 dãy), `reserve-3` và `credit-1/7` (chưa
  kịp tích đủ credit) có tỉ số xấu nhất đúng 3, trung bình ~1,53, trong
  khi `greedy-pair` xấu nhất 11/9 (`L=2`) / 9/7 (`L=3`), trung bình
  ~1,01. Tỉ số xấu nhất của reserve-3 leo 2 → 5/2 → 3 → 7/2 khi horizon
  2 → 5: giữ 3 bộ xử lý trống cắt thông lượng job hẹp xuống một nửa, nên
  không có ràng buộc đến đủ mạnh thì tỉ số cạnh tranh không bị chặn —
  đúng chỗ arrival constraints của bài báo phải gánh.
- **Van xả áp lực cứu một phần**: `reserve-aged1` xấu nhất 12/7 (`L=2`) /
  11/7 (`L=3`) nhưng để muộn 174/414 dãy; `reserve-aged2` xấu nhất 9/4,
  muộn 66 dãy (`L=2`) và 0 dãy (`L=3`, horizon 4); `reserve-q3` 17/8 và
  13/6. Không van nào vừa giữ đúng giờ tuyệt đối vừa chặn tỉ số ở mức
  greedy.
- **Game đối kháng chính xác**: online tối ưu không ràng buộc bằng đúng
  greedy ở mọi horizon đã đo (H=4: 11/9 cho `L=2`, 4/3 cho `L=3`), và
  cấm idle chủ động không đổi giá trị — idle chỉ có giá trị cho ràng
  buộc muộn, không cho flow. Ép allowance 0 nâng giá trị minimax lên
  3/2 (H=2), 11/6 (H=3), 9/4 (H=4) cho cả hai `L`; allowance 1/2 cho
  **cùng giá trị** ở các horizon này vì một job rộng muộn duy nhất trong
  một job rộng đã phá 1/2 — allowance dài hạn vô hình ở horizon hữu hạn
  ngắn.
- **Credit hoạt động đúng thiết kế ở chế độ episode lặp**: đối thủ thích
  ứng theo quyết định bắt đầu cặp, 70 episode: `alpha=0` không bao giờ
  bắt cặp, tỉ số 4/3, muộn 0; `alpha=1/7` bắt cặp đúng 10 lần, tỉ lệ
  muộn đúng 1/7, tỉ số 5/4 (`L=2`) / 11/9 (`L=3`); `alpha=1/5` muộn đúng
  1/5, tỉ số 11/9 / 25/21; `alpha=1/2` muộn đúng 1/2, tỉ số 10/9 / 13/12.
  Tỉ lệ muộn không bao giờ vượt allowance ở mọi `alpha` đã đo.
- **Độ hạt allowance**: một lần muộn cần `(1-alpha)/alpha` job rộng đúng
  giờ trước đó (6 lần tại 1/7, 4 lần tại 1/5) — khớp ngưỡng abstract
  công bố theo nghĩa cơ chế, và giải thích vì sao credit-1/7 trùng
  reserve-3 trong mọi liệt kê horizon ≤ 4: chưa đủ job rộng để mở khoá
  cặp đầu tiên.
- **Burst cap quyết định**: giới hạn 1 job hẹp/slot hạ tỉ số xấu nhất
  reserve-3 xuống 13/7 và greedy xuống 9/8; cho phép 3 job hẹp/slot nâng
  greedy lên 9/7 nhưng reserve vẫn 3 (xấu nhất đến từ dãy không có job
  rộng). Bỏ job hỗn hợp hẹp+rộng cùng slot không đổi tỉ số xấu nhất nào,
  chỉ giảm số dãy muộn của greedy 543 → 112.
- **Lỗi bắt được khi dựng lab**: DP offline ban đầu coi slot trống trước
  lượt đến tương lai là kết thúc (OPT trả 1 thay vì 5), và cả DP lẫn
  game đối kháng lặp vô hạn khi idle ở giai đoạn drain — cả hai có test
  hồi quy; oracle brute-force đối chiếu DP trên mẫu xác định horizon 3
  cho cả bản không ràng buộc và có allowance.

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test
python3 -m benchmarks.bench             # 8 bảng, ~67 giây
```

## English summary

Exact finite-horizon reconstruction (stdlib Python, `Fraction`) of the
non-clairvoyant scheduling problem in the abstract of arXiv:2612.36838:
5 processors, narrow jobs (width 2, hidden duration 1 or L in {2,3}),
wide jobs (width 3, duration 1), total flow time, and a long-term bound
alpha on late wide starts. Includes an exact offline DP cross-checked
against a brute-force oracle, greedy/reserve/aged/queue-pressure/credit
online policies, exhaustive arrival-sequence enumeration, and an exact
adaptive-adversary minimax game. Findings: pure reserve collapses
(worst ratio 3 at horizon 4, growing with horizon) when wide jobs never
arrive, so arrival constraints are load-bearing; greedy is exactly the
optimal unconstrained online policy and intentional idling has no flow
value; allowance 1/2 is indistinguishable from 0 at short horizons;
the credit-reserve policy hits its late fraction exactly (1/7, 1/5,
1/2) over repeated adversarial episodes with ratios improving in alpha.
The paper's tight constants are the author's claims, not reproduced
here — only the abstract was read.

## Giấy phép

MIT.
