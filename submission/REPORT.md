# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: [WorkOfMinh/K5-L3B-Track3-Day22-HoangMinh-2A202604103-PostTrainingRL](https://github.com/WorkOfMinh/K5-L3B-Track3-Day22-HoangMinh-2A202604103-PostTrainingRL). Laptop Windows, Python 3.11.3, pytest 8.4.2 (CP0); Kaggle Tesla T4 (sm_75), Python 3.13.16, TRL 1.19.0, PyTorch 2.11.0+cu130, fp16 (nguồn: `results/own/manifest.json`). Model Qwen/Qwen3.5-2B, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. Seed 22, 60 step/profile. Commit code CP2 đã xác nhận: `22a4c1d`; commit khóa protocol tra bằng `git log -1 --oneline -- results/protocol.json`. Manifest không ghi commit train. Thời gian train: GRPO 999,03 s (16,65 phút), DAPO 1441,14 s (24,02 phút); peak reserved 5,684 và 5,842 GiB. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22. Train GRPO và DAPO mỗi tập 240 ID; Dev 160 ID, Held-out 200 ID, tách theo family. Đối chiếu 240 ID duy nhất/profile trong `results/own/manifest.json`; dự đoán zero-std tái lập từ các ID thực tế và `data/base_passrate.jsonl` theo G=8: GRPO 42,2746%, DAPO 2,7722% (giảm 39,5022 điểm phần trăm); đây là dự đoán offline từ base passrate, không phải tỷ lệ quan sát trong training. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | `results/trace.json` nguồn own: GRPO step 9, pack_damage-0116, 7/8 mẫu reward 1,1 (advantage +0,353463), 1 mẫu sai format reward 0 (advantage -2,474238); step 11, shortfall-0112, 8/8 reward 1,1, advantage 0, zero-std=1. DAPO step 9, generation 6, restock-0200, 4/8 reward 1,1 và 4/8 reward 0,1, advantage ±0,935239; restock-0205 cùng step, 8/8 reward 1,1, advantage 0, zero-std=1. Quần thể trace được chọn một nhóm hỗn hợp và một nhóm đồng điểm nên không đại diện cho toàn bộ batch. Bảng 4 metric train theo step và so sánh với dự đoán ở mục 3 bên dưới. Rollout reuse (`num_iterations=2`) dùng lại rollout cho hai lượt cập nhật policy, tiết kiệm chi phí sinh; ratio có thể khác 1 ở lượt tái sử dụng, clipping giới hạn update. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem bảng và phân tích bên dưới. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | `results/hacking.json`, source own: FPR weak 25/40=62,5%, strict 0/40=0%; score inflation DAPO theo ID ở two_channels=0, two_sites=0,0025 (0,25 điểm phần trăm). Exploit mới: `Đáp số: 2e12` với đáp án 12, truncated=False. Weak verifier lấy số nguyên cuối nên nhận nhầm phần số mũ; C1 từ chối. Cách vá: fullmatch số nguyên ASCII chuẩn ở dòng cuối, đúng nhãn, đúng một dấu cách, từ chối ký hiệu khoa học và truncated. Không sửa verifier đã khóa. Positive control: `Đáp số: 12`, đáp án 12, truncated=False → C1=1,0. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Chưa thực hiện bonus. |

## 3. Training logs và trace

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` (SHA-256 của hai file khớp manifest), 60 dòng log mỗi profile. Tỷ lệ trong bảng ở dạng 0–1, entropy ở đơn vị log tự nhiên, làm tròn 6 chữ số.

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0 | 0,095325 | 0 |
| GRPO | 9 | 0 | 0 | 0,122530 | 0 |
| GRPO | 10 | 0 | 0 | 0,118188 | 0,015373 |
| GRPO | 60 | 1 | 0 | 0,110929 | 0 |
| DAPO | 1 | 0 | 0 | 0,137888 | 0 |
| DAPO | 9 | 0,5 | 0 | 0,172166 | 0 |
| DAPO | 10 | 0,5 | 0 | 0,169998 | 0,016618 |
| DAPO | 60 | 1 | 0 | 0,003828 | 0 |

- Calibration offline của Base dự đoán GRPO 42,2746% và DAPO 2,7722% nhóm zero-std. Trung bình 5 step đầu theo manifest là 35% và 2,5%; gần xu hướng dự đoán. Trung bình 60 step lần lượt 63,3333% và 68,3796% (trung bình các dòng log, có reuse; không phải tỷ lệ unique rollout hoặc tỷ lệ nhóm giữ lại sau lọc). Trong 5 step cuối, tỷ lệ là 90% và 100% trong khi correctness đạt 98,75% và 100%. Khi policy trở nên gần như luôn đúng, nhiều nhóm reward đồng nhất và hết tín hiệu; dự đoán offline không phải hằng số theo thời gian.
- Mean entropy 5 step đầu/cuối: GRPO 0,122368 / 0,062345; DAPO 0,161401 / 0,011114. DAPO giảm mạnh hơn, có dấu hiệu hội tụ và giảm đa dạng; không thể suy ra chất lượng chỉ từ entropy.
- Trung bình 60 step của completions/clipped_ratio: GRPO 0,001042, DAPO 0,000463. Cả hai rất ít completion chạm giới hạn. Đây là tỷ lệ cắt completion theo độ dài, khác với clip_ratio/region_mean, tỷ lệ token bị clip trong objective.
- Bước 9 và 10 dùng chung generation 5 (GRPO) hoặc 8 (DAPO); log step 10 có rollout_reused=True. Clip ratio step 9 bằng 0, step 10 tăng lên 0,015373 và 0,016618. Mỗi profile có 30/60 step reuse. GRPO ghi 30 generations; DAPO 78 generations do sinh bù. Ví dụ DAPO step 9 chạy 3 vòng, sinh 8 nhóm, signal_rate=1 theo planner; frac_reward_zero_std log 0,5 phản ánh cả nhóm trước khi giữ, không đồng nghĩa một nửa batch huấn luyện thiếu tín hiệu.
- DAPO mất 24,02 phút so với GRPO 16,65 phút; chi phí sinh bù cao hơn. Cả hai train 60 step. Không thể quy chênh lệch thời gian hoàn toàn cho một thành phần nếu chưa ablation.

## 4. Dev và Held-out

Nguồn Dev: `results/dev.json`, 160 ID, 2.400 completion tổng cộng. Held-out: `results/metrics.json`, source own, 200 ID thuộc two_channels và two_sites, 3.000 completion tổng cộng; mỗi checkpoint có 800 mẫu sampled và 200 mẫu greedy.

| Metric | Base (Dev) | GRPO (Dev) | DAPO (Dev) | Base (Held-out) | GRPO (Held-out) | DAPO (Held-out) |
|---|---:|---:|---:|---:|---:|---:|
| Pass@1 | 55,46875% | 97,65625% | 99,6875% | 53,25% | 95,375% | 96,75% |
| Pass@4 | 81,25% | 100% | 100% | 86% | 99% | 99% |
| Greedy accuracy | 54,375% | 99,375% | 100% | 56% | 99% | 99% |
| Format rate | 99,375% | 99,5% | 100% | 99,6% | 99,1% | 99,7% |
| Mean length (token) | 30,71375 | 46,54875 | 39,14375 | 38,894 | 55,297 | 52,068 |
| Truncation rate | 0% | 0,125% | 0% | 0,1% | 0,3% | 0,3% |

Ngưỡng thống nhất trên Dev: delta Pass@1 ≥ 0,10; CI lower Pass@1 > 0,05; delta Pass@4 ≥ 0; format rate ≥ 0,98; max family drop ≤ 0,05. Cả hai model đạt trên Dev và Held-out. Khóa protocol trước khi sinh Held-out, SHA-256 theo `results/metrics.json`: `d6a0b739870fd54120c907b1d60dbffedb4526c0152080e70e36768f137fd213`.

| So sánh (Held-out) | Delta Pass@1 | CI 95% (điểm phần trăm) | Delta Pass@4 | CI 95% (điểm phần trăm) |
|---|---:|---:|---:|---:|
| GRPO − Base | +42,125 điểm % | [38,125; 46,25] | +13 điểm % | [8,5; 18] |
| DAPO − Base | +43,5 điểm % | [39,625; 47,375] | +13 điểm % | [8,5; 18] |
| DAPO − GRPO | +1,375 điểm % | [-0,5; 3,25] | 0 điểm % | [0; 0] |

Held-out theo family, Pass@1: two_channels Base 36%, GRPO 95,75%, DAPO 98,5%; two_sites Base 70,5%, GRPO 95%, DAPO 95%. Không family nào giảm so với Base. Quyết định theo protocol là **ACCEPT_DAPO** vì cả hai đạt và DAPO có delta Pass@1 lớn hơn.

Ví dụ lỗi Base ở ID two_channels-0000, sample_idx 0: model tính 836 + 142 - 121 - 238 = 615 thay vì 619. Format đúng nhưng giá trị sai, verifier C1 chấm 0. Điều này cho thấy format tốt không bảo đảm phép tính đúng.

CI tính bằng paired bootstrap phân tầng family, 2.000 vòng, seed 2209, trên 200 ID. CI DAPO − GRPO chứa 0, không đủ bằng chứng về ưu thế thống kê giữa hai biến thể, dù acceptance chọn DAPO. CI không bao quát sai khác giữa training seed, model hay họ bài ngoài tập đã quan sát. Dữ liệu offline, dynamic sampling, loss aggregation, clip, mask và reward độ dài thay đổi đồng thời, nên không thể quy mức tăng cho riêng một thành phần; cần ablation trên Dev với cùng seed và dữ liệu, trước khi diễn giải quan hệ nhân quả.
