# SkySolver — Edge-Case Hardening Design (2027-01-01)

## Mục tiêu & Chiến lược lắp ghép
Lắp vùng trời ít họa tiết theo 2 giai đoạn thực tế trên Android LAN:
1. **Giai đoạn 1 (`border_only` / Viền 1D):** Ghép toàn bộ mảnh viền trên cùng thành 1 hàng ngang `1 × N`, đối chiếu ngoài đời và **Chốt (Lock)** làm khung chuẩn.
2. **Giai đoạn 2 (`grid_2d` / Lưới 2D):** Chụp bổ sung 4–5 đợt mảnh giữa, giữ nguyên khung viền đã chốt và để Solver lấp dần xuống dưới (tùy chọn nhập `target_cols`).

## 6 edge case được xử lý đồng bộ
1. **Chuẩn hóa `scale_factor` theo thân lõi (core box):** Loại bỏ ảnh hưởng số lượng mấu lồi giữa đợt mảnh viền (3 mấu) và đợt mảnh giữa (4 mấu) bằng `measure_core_side(contour)`.
2. **Khử bóng mép bìa khi lấy mẫu màu CIELAB:** Lùi sâu vào thân mảnh theo tỉ lệ `max(6.0, 0.055 * core_side)`, lấy trung vị vùng `5×5` và loại bỏ pixel bóng quá tối (`L < 0.55 * piece_median_L`), tự động resample lùi thêm `3.5px` nếu vẫn tối.
3. **Cảnh báo đỏ `Dinh?` cho cặp mảnh dính nhau:** Mọi contour bị loại bởi hình dạng (ví dụ `aspect > 2.2`) nhưng có diện tích `>= 1.55 × median_area` đều được đưa vào `rejected_merged_contours` để vẽ viền đỏ trực quan trên ảnh annotated.
4. **Solver hỗ trợ `auto` / `border_only` / `grid_2d`, `target_cols` và `DELETE /api/grid/locks`:**
   - Tăng `BEAM_WIDTH = 10`.
   - `matcher.py` nới lọc cứng độ dài cạnh từ `10%` lên `12%`.
   - `border_only` nối toàn bộ mảnh viền trên cùng 1 hàng ngang `1 × N`.
   - `DELETE /api/grid/locks` bỏ chốt hàng loạt 1 chạm.
5. **Gán thủ công mảnh `#ID` + xoay `90°` trong Bottom Sheet Tab 3 & bộ lọc "Ẩn đã chốt" ở Tab 2.**
6. **Pinch-to-Zoom 2 ngón bằng Pointer Events trên lưới Bản Đồ Tab 3** (giữ nguyên tâm phóng to giữa 2 ngón tay, kèm kéo 1 ngón và nút `+ / - / Fit`).

## Tiêu chí kiểm chứng
- `pytest backend/tests/test_pipeline.py -v` pass cả test tổng hợp lẫn regression trên ảnh thật `batch_3_orig.jpg` (bắt cảnh báo `Dinh?`, màu viền sạch bóng `p5(L) >= 42`, `border_only` xếp `1 × 28`, core-side `scale_factor` nhất quán giữa border và interior).
- `npm run build` trong `frontend/` pass 0 lỗi TypeScript/Vite.
