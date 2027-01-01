# SkySolver — Unified Cluster & Rectangular Super-Piece Design (2027-01-01)

## Mục tiêu
Tận dụng các cụm mảnh đã ghép sẵn ngoài đời theo cả **2 cách** trên cùng một mô hình `ClusterRecord`:
1. **Chụp nguyên cụm chữ nhật (`image_rect`):** Giữ nguyên cụm `1×2`, `1×3`, `2×2`, `2×3` trên drap, chạm nhãn đỏ **`Dinh #k`** ở Tab 1 → chọn kích thước `R × C` → Backend tự cắt thành `R × C` mảnh con (giữ nguyên đường cong + màu CIELAB của các cạnh viền ngoài, đánh dấu `is_internal = True` cho các cạnh dính bên trong).
2. **Tạo cụm tự do hình bất kỳ (`manual`):** Nối các mảnh lẻ đã có trong kho (hình chữ L, chữ T, `1×2`...) bằng bảng lưới mini ở Tab 2 mà chưa cần biết tọa độ `(r, c)` trên tranh lớn.

## Thiết kế Backend
- `models.py`: Thêm `is_internal` trên `EdgeData`, `cluster_id` trên `PieceRecord`, `MergedBlobRecord`, `ClusterMember`, `ClusterRecord`, `CreateClusterRequest`, `PromoteClusterRequest`, `PromoteClusterResponse`.
- `segmentation.py`: Sắp xếp `rejected_merged_contours` theo thứ tự đọc và đánh nhãn `Dinh #bid`.
- `features.py`: Thêm `extract_rect_cluster_features(img_bgr, contour, rows, cols, scale_factor)`.
- `matcher.py`: Bỏ qua mọi cạnh có `is_internal = True` (`Cost = inf`).
- `solver.py`:
  - **Lock propagation:** Nếu 1 mảnh trong cụm bị `Lock`, tự suy ra góc xoay toàn cục và khóa cứng các mảnh còn lại của cụm quanh điểm neo.
  - **Stage A (`border_only` / hàng 0):** Coi các cụm biên `1 × k` như 1 khối nguyên tử nhảy `+k` cột trong Beam Search và bước nối fallback.
  - **Stage B + C (`grid_2d`):** Thử đặt nguyên cụm tự do ở cả 4 góc xoay `0°, 90°, 180°, 270°`, tính chi phí chuẩn hóa trên toàn bộ cạnh biên ngoài đang tiếp xúc và quay lui nguyên khối nếu gặp ngõ cụt.
- `storage.py` & `main.py`: Lưu `clusters`, `next_cluster_id`, `batch_{id}_blobs.json`; thêm API `POST /api/batches/{batch_id}/promote-cluster`, `POST /api/clusters`, `DELETE /api/clusters/{cluster_id}`.

## Thiết kế Frontend
- **Tab 1 (`ScanTab.tsx`):** Hiện danh sách các cụm dính `Dinh #k` kèm modal chọn kích thước nhanh (`1×2`, `2×1`, `1×3`, `2×2`, `2×3`...) và nút **Tách siêu mảnh**.
- **Tab 2 (`InspectorTab.tsx`):** Thẻ **Cụm ghép sẵn** + modal **+ Tạo cụm** (lưới mini `3×3` / `4×4` / `5×5`, chạm chọn mảnh `#ID` + xoay `90°`), gắn nhãn `C#id` lên thẻ mảnh.
- **Tab 3 (`AssemblerTab.tsx`):** Gắn nhãn nhỏ `C#id` ở góc dưới-phải ô lưới thuộc cụm.
