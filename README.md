# SkySolver

Công cụ web dạng PWA chạy trên mạng LAN hỗ trợ lắp ghép tự động ~100–150 mảnh ghép hình (jigsaw puzzle) thuộc vùng bầu trời chuyển màu (tông cam, vàng nhạt, trắng xám, rất ít họa tiết).

## Bối cảnh & Ràng buộc thực tế

- **Tối giản & thực dụng:** Ưu tiên độ chính xác của thuật toán xử lý ảnh và trải nghiệm thao tác 1 tay trên màn hình dọc Android (Chrome).
- **Chạy LAN HTTP thường:** Mở trực tiếp trên điện thoại Android kết nối tới máy tính trong cùng Wi-Fi, không cần cấu hình HTTPS phức tạp.
- **Chụp ảnh bằng Camera gốc:** Sử dụng thẻ `<input type="file" accept="image/*" capture="environment">` để gọi thẳng ứng dụng Camera gốc của Android.
- **Tránh méo phối cảnh:** Trải mảnh ghép trên nền vải/giấy có màu tương phản mạnh (xanh dương đậm hoặc xanh lá đậm), chụp thành nhiều đợt (batch) khoảng 20–30 mảnh ở giữa khung hình.

## Quy trình vận hành (5 bước)

1. **Quét theo đợt & Gom vào bộ nhớ chung (Batch Ingestion):** Chụp 4–5 ảnh khay mảnh; hệ thống tách từng mảnh khỏi nền, chuẩn hóa tỉ lệ kích thước giữa các đợt, gán mã `#ID` duy nhất toàn cục (`#1`, `#2`, ..., `#N`) và lưu xuống ổ đĩa để tắt server bật lại không mất dữ liệu.
2. **Kiểm tra & Dọn nhiễu (Visual Verification):** Trả về ảnh gốc từng đợt có vẽ viền và in số `#ID` lớn đè lên từng mảnh để đối chiếu bằng mắt trên bàn; cho phép xóa contour nhiễu hoặc sửa tay kiểu cạnh nếu nhận nhầm.
3. **Trích xuất đặc trưng & Lập ma trận khớp (Feature & Matrix):** Trích xuất hình dáng đường cong 4 cạnh và dải màu viền của toàn bộ mảnh trong pool, sau đó tính ma trận độ khớp giữa mọi cặp cạnh có thể ghép với nhau.
4. **Tự động lắp ghép ra bản đồ lưới (Auto-Assembly):** Ghép hàng viền thẳng trên cùng trước, sau đó lấp dần xuống các hàng dưới theo ràng buộc đồng thời nhiều cạnh; xuất bản đồ lưới 2D hiển thị từng mảnh đã xoay đúng chiều kèm mức độ tin cậy:
   - **Xanh:** rất chắc chắn
   - **Vàng:** phân vân
   - **Đỏ:** khó
5. **Lắp ngoài đời & Chốt điểm neo (Human-in-the-loop):** Đối chiếu `#ID` trên bàn để lắp thật; ô khớp bấm **Chốt (Lock)**, ô đoán sai đổi sang ứng viên `#2`/`#3` rồi bấm **Chạy lại Solver** để tính lại phần còn lại dựa trên các ô đã chốt.

## Trạng thái dự án

- [x] Khởi tạo repository, `.gitignore`, `.gitattributes`, `README.md`
- [ ] Chờ đặc tả công nghệ & thiết kế màn hình (Prompt 2)
