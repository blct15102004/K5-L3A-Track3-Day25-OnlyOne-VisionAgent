# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** OnlyOne (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** L3A (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** https://github.com/blct15102004/K5-L3A-Track3-Day25-OnlyOne-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Bùi Lê Công Tuấn | 2A202603610 | Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA | Thực hiện toàn bộ bài lab (nhóm 1 thành viên) |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## BuiLeCongTuan-2A202603610

- Vai trò: Thực hiện toàn bộ (Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA)
- Phần đã làm (file / commit):
  - Host `Qwen/Qwen3-VL-4B-Instruct` (4-bit NF4) trên Google Colab T4 + ngrok.
  - Chuẩn bị, che PII và gán nhãn 13 ảnh BYOD (`submission/images/`, `submission/gold.jsonl`).
  - Hoàn thiện toàn bộ hàm TODO trong `src/lab25/` (`geometry.py`, `probe.py`, `pipeline.py`, `prompts.py`, `sweep.py`, `overlay.py`) và `submission/converter.py`.
  - Chạy `probe`, `sweep`, `main`, `overlays`, `stress`, `report` và tổng hợp `submission/report.md`.
- Điều đã hiểu được:
  - Cách thăm dò quy ước toạ độ VLM (`norm1000` / `xyxy`) thay vì đoán mò, khảo sát trade-off `max_pixels` vs `visual_tokens` (sweet spot `200704`), ép nhất quán đầu ra bằng `enforce_consistency()`, và phòng thủ visual prompt injection 3 lớp (Zero-Trust prompt + injection detector + consistency check).
- Khó khăn và cách xử lý:
  - Trên tài liệu viết tay (`pod_01`), VLM đọc đúng nội dung nhưng grounding quá rộng toàn trang (`[0, 0, 1000, 998]`, vượt `BOX_AREA_MAX`); `enforce_consistency()` đã tự động phát hiện và chuyển về `ABSTAIN` an toàn.
  - Đã che mờ PII trên toàn bộ ảnh hoá đơn/phiếu giao nhận trước khi lưu vào repo public.
