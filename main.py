import os
import asyncio
import cv2
import base64
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from database import Base, engine, SessionLocal
from models import Telur
from image_processing import process_both_sides

# Konfigurasi
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"

MODEL_PATH = r"C:\Users\hilmi\CITRA TELUR\efficientnet_telur_single_phase_new.keras"

# Load model
print("Loading model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Warning: Failed to load model: {e}")
    model = None

app = FastAPI()

# CORS untuk React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Base.metadata.create_all(bind=engine)

IMAGE_DIR = "images"
os.makedirs(IMAGE_DIR, exist_ok=True)

# Camera state
camera_state = {
    "cap_kanan": None,
    "cap_kiri": None,
    "is_active": False,
    "current_weight": None
}


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                print(f"Error broadcasting to client: {e}")
                disconnected.append(connection)
        
        for conn in disconnected:
            self.disconnect(conn)


manager = ConnectionManager()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_all_telur_data(db: Session):
    """Helper function to get all telur data"""
    data = db.query(Telur).all()
    return [
        {
            "id": d.id,
            "image_url_kanan": f"http://localhost:8000/get_image/{d.id}/kanan",
            "image_url_kiri": f"http://localhost:8000/get_image/{d.id}/kiri",
            "berat": d.berat,
            "grade": d.grade,
            "confidence": round(d.confidence, 2)
        }
        for d in data
    ]


@app.get("/")
def home():
    return {"message": "API Sortasi Telur Aktif"}


@app.post("/camera/start")
async def start_camera():
    """Start camera streaming"""
    if camera_state["is_active"]:
        return {"status": "already_active", "message": "Camera already active"}
    
    try:
        print("Attempting to open cameras...")
        
        # Try different camera indices
        camera_state["cap_kanan"] = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not camera_state["cap_kanan"].isOpened():
            print("Camera 1 (DSHOW) failed, trying index 0...")
            camera_state["cap_kanan"] = cv2.VideoCapture(0)
        
        camera_state["cap_kiri"] = cv2.VideoCapture(2, cv2.CAP_DSHOW)
        if not camera_state["cap_kiri"].isOpened():
            print("Camera 2 (DSHOW) failed, trying index 1...")
            camera_state["cap_kiri"] = cv2.VideoCapture(1)
        
        if not camera_state["cap_kanan"].isOpened():
            raise Exception("Failed to open camera kanan (tried index 1 and 0)")
        
        if not camera_state["cap_kiri"].isOpened():
            raise Exception("Failed to open camera kiri (tried index 2 and 1)")
        
        # Set camera properties
        for cap in [camera_state["cap_kanan"], camera_state["cap_kiri"]]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
        
        camera_state["is_active"] = True
        print("Cameras started successfully!")
        return {"status": "started", "message": "Cameras initialized successfully"}
    
    except Exception as e:
        print(f"Error starting cameras: {e}")
        # Clean up on error
        if camera_state["cap_kanan"]:
            camera_state["cap_kanan"].release()
        if camera_state["cap_kiri"]:
            camera_state["cap_kiri"].release()
        camera_state["cap_kanan"] = None
        camera_state["cap_kiri"] = None
        camera_state["is_active"] = False
        
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )


@app.post("/camera/stop")
async def stop_camera():
    """Stop camera streaming"""
    try:
        if camera_state["cap_kanan"]:
            camera_state["cap_kanan"].release()
        if camera_state["cap_kiri"]:
            camera_state["cap_kiri"].release()
        
        camera_state["is_active"] = False
        camera_state["cap_kanan"] = None
        camera_state["cap_kiri"] = None
        camera_state["current_weight"] = None
        
        print("Cameras stopped")
        return {"status": "stopped", "message": "Cameras stopped successfully"}
    
    except Exception as e:
        print(f"Error stopping cameras: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )


@app.get("/camera/status")
async def camera_status():
    """Get camera status"""
    return {
        "is_active": camera_state["is_active"],
        "current_weight": camera_state["current_weight"],
        "has_kanan": camera_state["cap_kanan"] is not None,
        "has_kiri": camera_state["cap_kiri"] is not None
    }


@app.get("/camera/frame/{side}")
async def get_camera_frame(side: str):
    """Get current frame from camera (kanan/kiri)"""
    if not camera_state["is_active"]:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "Camera not active"}
        )
    
    cap = camera_state["cap_kanan"] if side == "kanan" else camera_state["cap_kiri"]
    
    if cap is None or not cap.isOpened():
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": f"Camera {side} not available"}
        )
    
    ret, frame = cap.read()
    if not ret:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": "Failed to read frame"}
        )
    
    # Encode frame to JPEG
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    frame_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return {"frame": frame_base64, "status": "success"}


@app.post("/camera/set-weight")
async def set_weight(data: dict):
    """Set current weight for grading"""
    try:
        weight = float(data.get('weight', 0))
        if weight <= 0:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "Weight must be greater than 0"}
            )
        
        camera_state["current_weight"] = weight
        print(f"Weight set to: {weight}g")
        return {"status": "success", "weight": weight}
    
    except ValueError:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "Invalid weight value"}
        )
    except Exception as e:
        print(f"Error setting weight: {e}")
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": str(e)}
        )


@app.post("/camera/capture")
async def capture_and_grade():
    """Capture both cameras and perform grading"""
    try:
        # Validasi camera state
        if not camera_state["is_active"]:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "Camera not active. Please start camera first."}
            )
        
        if camera_state["current_weight"] is None:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "Weight not set. Please set weight first."}
            )
        
        if model is None:
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": "Model not loaded. Check backend logs."}
            )
        
        print("\n" + "="*60)
        print("Starting capture and grading...")
        
        # Validasi camera objects
        if camera_state["cap_kanan"] is None or camera_state["cap_kiri"] is None:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "Camera objects not initialized"}
            )
        
        if not camera_state["cap_kanan"].isOpened() or not camera_state["cap_kiri"].isOpened():
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "One or both cameras are not opened"}
            )
        
        # Capture frames
        ret_kanan, frame_kanan = camera_state["cap_kanan"].read()
        ret_kiri, frame_kiri = camera_state["cap_kiri"].read()
        
        if not ret_kanan:
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": "Failed to capture from right camera"}
            )
        
        if not ret_kiri:
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": "Failed to capture from left camera"}
            )
        
        # Validate frames
        if frame_kanan is None or frame_kanan.size == 0:
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": "Right camera frame is empty"}
            )
        
        if frame_kiri is None or frame_kiri.size == 0:
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": "Left camera frame is empty"}
            )
        
        # Process and grade
        berat = camera_state["current_weight"]
        
        try:
            final_label, final_conf, cropped_kanan, cropped_kiri = process_both_sides(
                model, frame_kanan, frame_kiri, berat
            )
        except Exception as e:
            print(f"Error during processing: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": f"Image processing error: {str(e)}"}
            )
        
        # Save to database
        db = SessionLocal()
        
        try:
            next_id = db.query(Telur).count() + 1
            
            save_path_kanan = f"images/image_kanan_{next_id}.jpg"
            save_path_kiri = f"images/image_kiri_{next_id}.jpg"
            
            # Pastikan folder images ada
            os.makedirs("images", exist_ok=True)
            
            # Save images
            success_kanan = cv2.imwrite(save_path_kanan, cropped_kanan)
            success_kiri = cv2.imwrite(save_path_kiri, cropped_kiri)
            
            if not success_kanan or not success_kiri:
                raise Exception("Failed to save one or both images")
            
            new_telur = Telur(
                image_path_kanan=save_path_kanan,
                image_path_kiri=save_path_kiri,
                berat=berat,
                grade=final_label,
                confidence=round(final_conf, 2)
            )
            
            db.add(new_telur)
            db.commit()
            db.refresh(new_telur)
            
            # Broadcast to WebSocket clients
            try:
                await manager.broadcast({
                    "type": "new_data",
                    "data": {
                        "id": new_telur.id,
                        "image_url_kanan": f"http://localhost:8000/get_image/{new_telur.id}/kanan",
                        "image_url_kiri": f"http://localhost:8000/get_image/{new_telur.id}/kiri",
                        "berat": new_telur.berat,
                        "grade": new_telur.grade,
                        "confidence": new_telur.confidence
                    }
                })
            except Exception as ws_error:
                print(f"Warning: Failed to broadcast to WebSocket clients: {ws_error}")
            
            # Reset weight
            camera_state["current_weight"] = None
            
            print(f"Grading completed: {final_label} ({final_conf:.2f}%)")
            print(f"Saved as ID #{new_telur.id}")
            print("="*60 + "\n")
            
            return {
                "status": "success",
                "id": new_telur.id,
                "grade": final_label,
                "confidence": round(final_conf, 2),
                "berat": berat,
                "message": f"Successfully graded as {final_label}"
            }
            
        except Exception as e:
            db.rollback()
            print(f"Database error: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": f"Database error: {str(e)}"}
            )
        finally:
            db.close()
    
    except Exception as e:
        print(f"Unexpected error in capture_and_grade: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"Unexpected error: {str(e)}"}
        )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    db = SessionLocal()
    
    try:
        initial_data = get_all_telur_data(db)
        
        await websocket.send_json({
            "type": "initial_data",
            "data": initial_data
        })
        
        while True:
            try:
                data = await websocket.receive_text()
                
                if data == "refresh":
                    refresh_data = get_all_telur_data(db)
                    
                    await websocket.send_json({
                        "type": "refresh_data",
                        "data": refresh_data
                    })
            except WebSocketDisconnect:
                print("Client disconnected")
                break
            except Exception as e:
                print(f"Error in WebSocket loop: {e}")
                break
                
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        manager.disconnect(websocket)
        db.close()


@app.post("/upload_telur/")
async def upload_telur(
    file_kanan: UploadFile = File(...),
    file_kiri: UploadFile = File(...),
    berat: float = Form(...),
    grade: str = Form(...),
    confidence: float = Form(...)
):
    db = SessionLocal()
    
    try:
        next_id = db.query(Telur).count() + 1
        
        file_kanan_name = f"image_kanan_{next_id}.jpg"
        file_kiri_name = f"image_kiri_{next_id}.jpg"
        
        file_kanan_path = f"{IMAGE_DIR}/{file_kanan_name}"
        file_kiri_path = f"{IMAGE_DIR}/{file_kiri_name}"
        
        with open(file_kanan_path, "wb") as f:
            f.write(await file_kanan.read())
        
        with open(file_kiri_path, "wb") as f:
            f.write(await file_kiri.read())
        
        new_data = Telur(
            image_path_kanan=file_kanan_path,
            image_path_kiri=file_kiri_path,
            berat=berat,
            grade=grade,
            confidence=confidence
        )
        db.add(new_data)
        db.commit()
        db.refresh(new_data)
        
        await manager.broadcast({
            "type": "new_data",
            "data": {
                "id": new_data.id,
                "image_url_kanan": f"http://localhost:8000/get_image/{new_data.id}/kanan",
                "image_url_kiri": f"http://localhost:8000/get_image/{new_data.id}/kiri",
                "berat": new_data.berat,
                "grade": new_data.grade,
                "confidence": round(new_data.confidence, 2)
            }
        })

        return {
            "status": "success",
            "id": new_data.id,
            "image_path_kanan": new_data.image_path_kanan,
            "image_path_kiri": new_data.image_path_kiri
        }
    finally:
        db.close()


@app.get("/data_telur/")
def get_telur():
    db = SessionLocal()
    try:
        data = db.query(Telur).all()
        return [
            {
                "id": d.id,
                "image_url_kanan": f"http://localhost:8000/get_image/{d.id}/kanan",
                "image_url_kiri": f"http://localhost:8000/get_image/{d.id}/kiri",
                "berat": d.berat,
                "grade": d.grade,
                "confidence": round(d.confidence, 2)
            }
            for d in data
        ]
    finally:
        db.close()


@app.get("/get_image/{id}/{sisi}")
def get_image(id: int, sisi: str):
    db = SessionLocal()
    try:
        data = db.query(Telur).filter(Telur.id == id).first()

        if not data:
            return JSONResponse(
                status_code=404,
                content={"error": "Data tidak ditemukan"}
            )

        if sisi.lower() == "kanan":
            if not os.path.exists(data.image_path_kanan):
                return JSONResponse(
                    status_code=404,
                    content={"error": "Image file not found"}
                )
            return FileResponse(data.image_path_kanan)
        elif sisi.lower() == "kiri":
            if not os.path.exists(data.image_path_kiri):
                return JSONResponse(
                    status_code=404,
                    content={"error": "Image file not found"}
                )
            return FileResponse(data.image_path_kiri)
        else:
            return JSONResponse(
                status_code=400,
                content={"error": "Sisi harus 'kanan' atau 'kiri'"}
            )
    finally:
        db.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)