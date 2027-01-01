# SkySolver

Công cụ web dạng PWA chạy trên mạng LAN hỗ trợ lắp ghép tự động ~100–150 mảnh ghép hình (jigsaw puzzle) thuộc vùng bầu trời chuyển màu (tông cam, vàng nhạt, trắng xám, rất ít họa tiết).

## Kiến trúc

- **Backend (`backend/`):** Python 3.11+, FastAPI, Uvicorn (`0.0.0.0:8000`), OpenCV (`opencv-python-headless`), NumPy, SciPy, Pillow.
  - `app/segmentation.py`: Tách mảnh bằng HSV + Morphology + chuẩn hóa tỉ lệ `scale_factor` về cạnh chuẩn `200.0`.
  - `app/features.py`: Co lõi (Mask Erosion) tìm 4 góc, xoay thẳng mảnh, cắt 4 cạnh theo chiều kim đồng hồ, resample `50` điểm đường cong & lấy màu viền CIELAB.
  - `app/matcher.py`: Ma trận chi phí `0.7 * norm_shape + 0.3 * norm_color` và thưởng Best Buddies `×0.75`.
  - `app/solver.py`: Beam Search (width=5) hàng viền trên cùng, lấp lưới 2D theo ràng buộc đa cạnh, quay lui giới hạn (tối đa 30 bước) và tìm kiếm thủ công Tab 4.
  - `app/storage.py`: Lưu trữ bền vững toàn bộ ảnh & trạng thái vào `./session_data/`.
- **Frontend (`frontend/`):** React + Vite + TypeScript + Tailwind CSS (PWA 4 tab thao tác 1 tay cho Android Chrome).

## Cài đặt lần đầu

```powershell
# Backend
cd backend
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# Frontend
cd ..\frontend
npm install
```

## 2 lệnh chạy ứng dụng

Mở **2 cửa sổ terminal** song song:

1. **Chạy Backend (cổng `8000`):**
   ```powershell
   cd backend; .\.venv\Scripts\uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. **Chạy Frontend PWA (cổng `5173`):**
   ```powershell
   cd frontend; npm run dev
   ```

## Kết nối từ điện thoại Android

1. Xem IP mạng LAN của máy tính (chạy `ipconfig`, lấy dòng `IPv4 Address`, ví dụ `192.168.1.15`).
2. Đảm bảo điện thoại và máy tính dùng **cùng Wi-Fi**.
3. Mở Chrome trên Android và truy cập: `http://<IP-MAY-TINH>:5173` (ví dụ `http://192.168.1.15:5173`).
4. (Tuỳ chọn) Bấm menu 3 chấm của Chrome → **Thêm vào màn hình chính** để ghim app PWA.

## Kiểm thử Backend

```powershell
cd backend; .\.venv\Scripts\pytest tests/ -v
```

## MCP Server (FastMCP `stdio` — Visual Tie-Breaker & Auto-QA)

Kết nối trực tiếp Multimodal LLM (trên PC) vào kho dữ liệu `./session_data/` (hoặc VPS qua HTTPS + cookie auth 7 ngày) bằng 16 Tools, 2 Resources và 3 Prompts:

- **Chế độ Local (đọc trực tiếp `session_data/`, đồng bộ an toàn qua `state.lock`):**

```json
{
  "mcpServers": {
    "skysolver": {
      "command": "D:/2027/jig-solver/backend/.venv/Scripts/python.exe",
      "args": ["-m", "app.mcp_server"],
      "cwd": "D:/2027/jig-solver/backend",
      "env": {
        "SKYSOLVER_DATA_DIR": "D:/2027/jig-solver/backend/session_data"
      }
    }
  }
}
```

- **Chế độ Remote VPS (`https://jigsolver.mtris.ggff.net`):**

```json
{
  "mcpServers": {
    "skysolver": {
      "command": "D:/2027/jig-solver/backend/.venv/Scripts/python.exe",
      "args": ["-m", "app.mcp_server"],
      "cwd": "D:/2027/jig-solver/backend",
      "env": {
        "SKYSOLVER_API_URL": "https://jigsolver.mtris.ggff.net",
        "SKYSOLVER_AUTH_USER": "admin",
        "SKYSOLVER_AUTH_PASSWORD": "<YOUR_PASSWORD>"
      }
    }
  }
}
```

- **Ảnh tranh mẫu (Reference Board):** Có thể chụp/upload trực tiếp trên **Tab 1 (Quét Khay)** trong PWA Android bằng nút **"Chụp / Đặt làm ảnh mẫu"**, hoặc gọi MCP tool `set_reference_board` / `get_reference_board`.

## Deploy trên VPS (Docker + Tailscale Private)

Một container duy nhất build sẵn Frontend tĩnh (`frontend/dist`) và chạy qua FastAPI trên cổng nội bộ Tailscale:

```bash
docker compose up -d --build
```

Mặc định bind vào `100.102.167.107:8088` (có thể ghi đè qua `SKYSOLVER_BIND_IP` và `SKYSOLVER_PORT`). Dữ liệu phiên được giữ bền vững trong Docker volume `skysolver_session_data` (`/app/session_data`).

Trên điện thoại Android: bật app **Tailscale** → mở Chrome truy cập `http://100.102.167.107:8088`.
