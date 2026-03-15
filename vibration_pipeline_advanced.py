import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime
from scipy.stats import kurtosis, skew
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import IsolationForest
import warnings

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# กำหนดค่าสีรูปแบบ Professional Look
# ---------------------------------------------------------
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("muted")


# ==============================================================================
# 1. Data Cleaning & Standardizing (การจัดการไฟล์และกรองคีย์เวิร์ดชื่ออุปกรณ์)
# ==============================================================================
def clean_equipment_name(raw_name):
    """
    ฟังก์ชัน Clean String สำหรับจัดกลุ่มชื่อ Equipment ให้ตรงตาม Keyword
    """
    if not raw_name:
        return "Unknown_Equipment"
        
    raw_name_lower = raw_name.lower()
    
    if "cooling" in raw_name_lower:
        return "Cooling_Pump_OAH_02"
    elif "motor" in raw_name_lower or "compressor" in raw_name_lower:
        return "Motor_Compressor_OAH_06"
    elif "jockey" in raw_name_lower:
        return "Jockey_Pump"
    else:
        # หากไม่เข้าเงื่อนไข จะคืนค่าเดิมที่ใช้ Under score แทนเว้นวรรค
        return re.sub(r'[^A-Za-z0-9]+', '_', raw_name)


def parse_vibration_file(filepath):
    """
    อ่านและแปลงข้อมูล Header + Flatten ตาราง Time-Amplitude จากไฟล์ .txt
    """
    raw_equipment = None
    meas_point = None
    date_time_str = None
    
    # จะเก็บ Time และ Amplitude ให้ครบเพื่อเอาไว้หา Sampling Rate สำหรับคำนวณ FFT
    times = []
    amplitudes = []
    
    is_data_section = False
    
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                    
                if line.startswith('Equipment:'):
                    raw_equipment = line.split('Equipment:')[1].strip()
                elif line.startswith('Meas. Point:'):
                    meas_point = line.split('Meas. Point:')[1].strip()
                elif line.startswith('Date/Time:'):
                    match = re.search(r'Date/Time:\s+([0-9]{2}-[a-zA-Z]{3}-[0-9]{2}\s+[0-9]{2}:[0-9]{2}:[0-9]{2})', line)
                    if match:
                        date_time_str = match.group(1)
                elif line.startswith('---------'):
                    is_data_section = True
                    continue
                elif is_data_section:
                    parts = line.split()
                    # ตารางเรียงข้อมูล Time(mS) และ Amplitude(G-s) สลับกัน 4 คู่ใน 1 บรรทัด
                    for i in range(0, len(parts), 2):
                        if i + 1 < len(parts):
                            t_str = parts[i]
                            a_str = parts[i+1]
                            # ทิ้งค่าที่เป็นเพียงจุด .
                            if t_str == '.' or a_str == '.':
                                continue
                            try:
                                t_ms = float(t_str)
                                a_g = float(a_str)
                                times.append(t_ms)
                                amplitudes.append(a_g)
                            except ValueError:
                                pass
                                
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None
        
    if not amplitudes or not date_time_str:
        return None
        
    try:
        dt = datetime.strptime(date_time_str, '%d-%b-%y %H:%M:%S')
    except Exception:
        dt = None
        
    # Standardize Equipment Name
    equipment_clean = clean_equipment_name(raw_equipment)
        
    return {
        'Date': dt,
        'Equipment': equipment_clean,
        'Meas_Point': meas_point,
        'Time_mS': np.array(times),
        'Raw_Amplitudes': np.array(amplitudes)
    }

# ==============================================================================
# 2. Feature Engineering & FFT (หาเวลาและโดเมนความถี่)
# ==============================================================================
def extract_features(parsed_data):
    """
    คำนวณ Overall RMS, Peak, Crest Factor, Kurtosis, Skewness, และ Dominant Frequency
    """
    raw_amp = parsed_data['Raw_Amplitudes']
    time_ms = parsed_data['Time_mS']
    
    # -- Time-Domain Features --
    rms = np.sqrt(np.mean(raw_amp**2))
    peak = np.max(np.abs(raw_amp))
    crest_factor = peak / rms if rms > 0 else 0
    kurt = kurtosis(raw_amp, fisher=True) # Fisher's Definition (Normal = 0)
    skewness = skew(raw_amp)
    
    # -- Frequency-Domain Feature (FFT) --
    dom_freq = 0.0
    if len(time_ms) > 1:
        # หาอัตราการสุ่มตัวอย่าง (Sampling Rate) จากผลต่างของเวลาในหน่วยวินาที
        dt_seconds = np.median(np.diff(time_ms)) / 1000.0  
        if dt_seconds > 0:
            sample_rate = 1.0 / dt_seconds
            n_samples = len(raw_amp)
            
            # รัน FFT ฝั่งสัญญาณจริงบวก (Real FFT)
            yf = rfft(raw_amp)
            xf = rfftfreq(n_samples, d=dt_seconds)
            
            # ละทิ้งความถี่ 0 Hz (DC Component) เพื่อหาตัวเด่นจริงๆ
            magnitude = np.abs(yf)
            if len(magnitude) > 1:
                idx_max = np.argmax(magnitude[1:]) + 1 
                dom_freq = xf[idx_max]
                
    return {
        'RMS': rms,
        'Peak': peak,
        'Crest_Factor': crest_factor,
        'Kurtosis': kurt,
        'Skewness': skewness,
        'Dominant_Freq_Hz': dom_freq
    }

def create_dataset_pipeline(data_folder):
    """วนลูปจัดการไหลของข้อมูลจากทุกไฟล์เข้าสู่ Pandas DataFrame"""
    all_files = glob.glob(os.path.join(data_folder, "*.txt"))
    records = []
    
    print(f"กำลังประมวลผลไฟล์ทั้งหมด {len(all_files)} ไฟล์ ในโฟลเดอร์ {data_folder} ...")
    
    for f in all_files:
        parsed_data = parse_vibration_file(f)
        if parsed_data and parsed_data['Date'] is not None:
            features = extract_features(parsed_data)
            
            record = {
                'Date': parsed_data['Date'],
                'Equipment': parsed_data['Equipment'],
                'Meas_Point': parsed_data['Meas_Point'],
                'File': os.path.basename(f)
            }
            # รวม Dictionary
            record.update(features)
            records.append(record)
            
    df = pd.DataFrame(records)
    if not df.empty:
        df.sort_values(by='Date', inplace=True)
        df.reset_index(drop=True, inplace=True)
        
    return df

# ==============================================================================
# 3. Isolation Forest Tuning (โมเดลรองรับ Dataset ขนาดเล็ก)
# ==============================================================================
def train_anomaly_models_per_equipment(df):
    """
    จัดกลุ่มสร้างโมเดล Isolation Forest แยกรายอุปกรณ์ (หา Outlier เทียบกับสถิติของเครื่องตัวเอง)
    """
    results_df = df.copy()
    results_df['Anomaly_Status'] = 1 # เริ่มต้นตั้งค่า ปกติ (1)
    
    equipments = results_df['Equipment'].unique()
    models = {}
    
    for eq in equipments:
        idx = results_df['Equipment'] == eq
        eq_data = results_df.loc[idx]
        
        # เลือก Features สำหรับเทรน
        X = eq_data[['RMS', 'Peak', 'Crest_Factor', 'Kurtosis', 'Skewness', 'Dominant_Freq_Hz']].values
        
        n_samples = len(eq_data)
        
        # กฎปรับจูนค่า Contamination ให้เหมาะสมกับ Small Dataset
        if n_samples < 3:
            # ข้อมูลร้อยเกินไปที่จะหา Anomaly ทางสถิติ ผ่านโมเดล
            print(f"   - แจ้งเตือน: {eq} มีแค่ {n_samples} จุด โมเดลจะสมมติให้เป็นค่าปกติทั้งหมด")
            continue
            
        elif n_samples < 10:
            contam = 0.2  # หากมีข้อมูลน้อย ยอมให้ 20% เป็น Anomaly ได้ (เช่น 1 จาก 4-5 จุด)
        else:
            contam = 0.1  # ค่ามาตรฐาน 10%
        
        # n_estimators=50 เพื่อไม่ให้โมเดลซับซ้อนเกินกว่าจำนวน Sample
        model = IsolationForest(n_estimators=50, contamination=contam, random_state=42)
        model.fit(X)
        preds = model.predict(X)
        
        results_df.loc[idx, 'Anomaly_Status'] = preds
        models[eq] = model
            
    return results_df, models

# ==============================================================================
# 4. Visualization & ISO 10816-3 Dashboard (พล็อตพร้อมโซนแถบสี)
# ==============================================================================
def visualize_trend_with_iso_zones(df):
    """
    วาดกราฟ Trend รูปแบบ Dashboard 1 อุปกรณ์ต่อ 1 ภาพ และใส่พารามิเตอร์ Background Zone
    """
    # -------------------------------------------------------------
    # 📌 พารามิเตอร์เกณฑ์ ISO 10816-3 Threshold Zones สำหรับ G-s
    # ท่านสามารถปรับตัวเลขเหล่านี้ (THRESH_A_B, THRESH_B_C, THRESH_C_D) 
    # ได้ตามความเหมาะสมของสเกลเกณฑ์เซ็นเซอร์เครื่องจักรแต่ละประเภทในภายหลัง
    # -------------------------------------------------------------
    THRESH_A_B = 0.20   # เส้นแบ่ง Zone A (เขียว) ไป Zone B (เหลืองอ่อน)
    THRESH_B_C = 0.40   # เส้นแบ่ง Zone B (เหลืองอ่อน) ไป Zone C (ส้ม)
    THRESH_C_D = 0.60   # เส้นแบ่ง Zone C (ส้ม) ไป Zone D (แดง)
    
    equipments = df['Equipment'].unique()
    
    for eq in equipments:
        eq_data = df[df['Equipment'] == eq]
        
        x_dates = eq_data['Date'].values
        y_rms = eq_data['RMS'].values
        anomalies = eq_data[eq_data['Anomaly_Status'] == -1]
        
        fig, ax = plt.subplots(figsize=(11, 6))
        
        # พล็อตค่า Max สูงสุดเพื่อกั้นโชว์ Zone ขอบบน (เผื่อกราฟทะลุโซน D ไปเยอะๆ)
        max_limit = max(y_rms.max() * 1.5, THRESH_C_D * 1.5)
        
        # 1. แถบสีพื้นหลังแนวนอน (Background Zones) อิงโซน ISO
        ax.axhspan(0, THRESH_A_B, color='green', alpha=0.15, label='Zone A (Good)')
        ax.axhspan(THRESH_A_B, THRESH_B_C, color='yellow', alpha=0.15, label='Zone B (Satisfactory)')
        ax.axhspan(THRESH_B_C, THRESH_C_D, color='orange', alpha=0.15, label='Zone C (Warning)')
        ax.axhspan(THRESH_C_D, max_limit, color='red', alpha=0.15, label='Zone D (Danger)')
        
        # 2. เส้นกราฟ Time-Series ของ RMS
        ax.plot(x_dates, y_rms, color='#1f77b4', marker='o', linestyle='-', linewidth=2.5, markersize=8, label='RMS Trend (G-s)')
        
        # 3. จุดมาร์คกากบาทสีแดง สำหรับจุดที่ Machine Learning บอกว่าเป็น Anomaly (-1)
        if not anomalies.empty:
            ax.scatter(anomalies['Date'].values, anomalies['RMS'].values, 
                       color='red', marker='X', s=250, zorder=6, edgecolors='black', label='Model Anomaly (X)')
                       
        # 4. ตกแต่งกราฟให้สมบูรณ์สวยงาม
        ax.set_title(f"Comprehensive Vibration Dashboard\nEquipment: {eq}", fontsize=15, fontweight='bold', pad=15)
        ax.set_xlabel('Date (Time)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Overall RMS (Acceleration in G-s)', fontsize=12, fontweight='bold')
        ax.set_ylim(0, max_limit)
        
        # Format แกนเวลาให้โชว์ เดือน และ ปี สวยงามอ่านง่าย
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
        fig.autofmt_xdate(rotation=30)
        
        # วาง Legend ให้ไปอยู่ขอบขวาไม่บังเนื้อกราฟหลัก
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=11, frameon=True, shadow=True)
        
        plt.tight_layout()
        
        # Save ออกมาเป็นตัวๆ
        img_filename = f"Dashboard_{eq}.png"
        plt.savefig(img_filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        print(f"[Exported] สร้างแดชบอร์ดของเครื่อง {eq} -> {img_filename}")

# ==============================================================================
# Script Execution Flow
# ==============================================================================
if __name__ == "__main__":
    target_folder = "./data"
    
    print("="*70)
    print(" ISO 10816-3 INSPIRED VIBRATION INTELLIGENCE (WITH ML & FFT) ")
    print("="*70)
    
    # รัน Pipleine ทำความสะอาดข้อมูลและสกัด Features
    df_pipeline = create_dataset_pipeline(target_folder)
    
    if df_pipeline.empty:
        print(f"\n[Error] ไม่พบไฟล์ข้อมูล .txt ใน {target_folder} ระบบหยุดทำงาน")
    else:
        print("\n--- ยืนยันการ Clean ข้อมูลตาม Equipment ---")
        counts = df_pipeline['Equipment'].value_counts()
        print(counts)
        print("-" * 40)
        
        # รัน Anomaly Model
        print("\n>> เริ่มต้นเทรนโมเดลเพื่อตรวจหาความผิดปกติ (Isolation Forest Tuning) ...")
        df_results, eq_models = train_anomaly_models_per_equipment(df_pipeline)
        
        count_anomaly = len(df_results[df_results['Anomaly_Status'] == -1])
        print(f">> [สำเร็จ] ภาพรวมมีจุดที่น่าสงสัย (Anomaly Status = -1) หลงเหลืออยู่ {count_anomaly} ระเบียน")
        
        # รัน Dashboard 
        print("\n>> สร้างภาพกราฟแดชบอร์ด (ISO Zones) ทีละเครื่องจักร ...")
        visualize_trend_with_iso_zones(df_results)
        
        # Save ลง CSV ที่มี Features แบบจัดเต็ม
        csv_file = "vibration_advanced_features.csv"
        df_results.to_csv(csv_file, index=False)
        print(f"\n[Completed] จัดทำ Report ข้อมูลลงไฟล์ {csv_file} เสร็จสิ้น")
