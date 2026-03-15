import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy.integrate import cumulative_trapezoid
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score

import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# กำหนด Style ให้กับกราฟดูมีความเป็นมืออาชีพ (Professional Look)
# ---------------------------------------------------------
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Set2")

def parse_vibration_file_to_chunks(filepath, chunk_size=300):
    """
    อ่านไฟล์ txt ถอดรหัสวันที่และค่า G-s แล้วแบ่งเป็น Chunk ย่อย 
    เพื่อจำลองการเก็บข้อมูลแบบต่อเนื่องให้ Time-Series ยาวขึ้น เหมาะสมจะเทรนโมเดล
    """
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
        
    date_time_str = None
    data_lines = []
    is_data = False
    
    # 1. ดึงค่า metadata และ data
    for line in lines:
        line = line.strip()
        if line.startswith('Date/Time:'):
            match = re.search(r'Date/Time:\s+([0-9]{2}-[a-zA-Z]{3}-[0-9]{2}\s+[0-9]{2}:[0-9]{2}:[0-9]{2})', line)
            if match:
                date_time_str = match.group(1)
                
        if line.startswith('---------'):
            is_data = True
            continue
            
        if is_data and line:
            parts = line.split()
            # ข้อมูลเรียงเป็นกลุ่ม (Time, Amplitude) ต่อเนื่องกัน
            for i in range(0, len(parts), 2):
                if i+1 < len(parts):
                    try:
                        time_ms = float(parts[i])
                        amp_g = float(parts[i+1])
                        data_lines.append([time_ms, amp_g])
                    except ValueError:
                        pass
                        
    if not date_time_str or not data_lines:
        return []
        
    try:
        dt = datetime.strptime(date_time_str, '%d-%b-%y %H:%M:%S')
    except Exception:
        dt = datetime.now()
        
    df = pd.DataFrame(data_lines, columns=['Time_mS', 'Amplitude_G'])
    df['Time_S'] = df['Time_mS'] / 1000.0
    
    # 2. แบ่งข้อมูลเป็น Chunk เพื่อสร้าง Time-Series 
    # (จำลองการทำงานของเซ็นเซอร์ที่เก็บเป็นรอบๆ ทำให้มีปริมาณ Window เพียงพอ)
    chunks = []
    num_chunks = len(df) // chunk_size
    if num_chunks == 0:
        num_chunks = 1
        
    for i in range(num_chunks):
        sub_df = df.iloc[i*chunk_size : (i+1)*chunk_size].copy()
        
        # แปลงความเร่ง (G) ให้เป็นความเร็ว (m/s^2)
        sub_df['Acc_mps2'] = sub_df['Amplitude_G'] * 9.80665
        
        # อินทิเกรตแบบ Numerical เพื่อให้ได้ Velocity (m/s) แล้วแปลงเป็น mm/s
        if len(sub_df) > 1:
            vel_mps = cumulative_trapezoid(sub_df['Acc_mps2'], sub_df['Time_S'], initial=0)
            vel_mms = vel_mps * 1000.0
            vel_mms = vel_mms - np.mean(vel_mms) # Remove DC offset
            
            # คำนวณ Root Mean Square (RMS) ของ Velocity
            rms_vel = np.sqrt(np.mean(vel_mms**2))
            
            # ลำดับเวลาเดินไปข้างหน้าเล็กน้อยเพื่อความต่อเนื่อง
            chunk_dt = dt + timedelta(seconds=i)
            
            chunks.append({
                'timestamp': chunk_dt,
                'rms_velocity_mms': rms_vel,
                'max_g': sub_df['Amplitude_G'].max(),
                'min_g': sub_df['Amplitude_G'].min()
            })
            
    return chunks

def apply_iso_10816_label(rms_value):
    """
    แบ่งโซนความเสี่ยงอิงมาตรฐาน ISO 10816-3 (ระดับกลุ่ม Class II - Medium machines ทั่วไป)
    A: Normal (<= 1.12), B: Satisfactory (1.13 - 2.8), C: Warning (2.81 - 7.1), D: Danger (> 7.1)
    """
    if rms_value <= 1.12: return 'Zone A (Normal)'
    elif rms_value <= 2.8: return 'Zone B (Satisfactory)'
    elif rms_value <= 7.1: return 'Zone C (Warning)'
    else: return 'Zone D (Danger)'

# =========================================================================
# 1. Data Preprocessing & Feature Engineering
# =========================================================================
def load_and_preprocess_data(data_dir):
    all_files = glob.glob(os.path.join(data_dir, "*.txt"))
    if not all_files:
        print("ไม่พบไฟล์ .txt ในโฟลเดอร์:", data_dir)
        return pd.DataFrame()
        
    all_chunks = []
    for fpath in all_files:
        chunks = parse_vibration_file_to_chunks(fpath, chunk_size=300)
        all_chunks.extend(chunks)
        
    df = pd.DataFrame(all_chunks)
    df.sort_values(by='timestamp', inplace=True) # เป็น Time-Series Dataset ที่ถูกต้อง
    df.reset_index(drop=True, inplace=True)
    
    # ใส่ Label หรือ Threshold ตาม ISO 10816-3 (A, B, C, D) 
    df['Status'] = df['rms_velocity_mms'].apply(apply_iso_10816_label)
    
    # จำลอง Ground Truth: สร้าง True Anomaly Label (1 = ปกติ, -1 = ผิดปกติ) จาก ISO Class C และ D
    df['True_Anomaly'] = df['Status'].apply(lambda x: -1 if 'Warning' in x or 'Danger' in x else 1)
    
    return df

# =========================================================================
# 2. Modeling (Isolation Forest ONLY)
# =========================================================================
def run_isolation_forest(df):
    """ 
    โมเดล: Isolation Forest (Unsupervised Learning) 
    เป้าหมาย: ค้นหาความผิดปกติ (Anomaly) ที่เกิดขึ้นจากความสั่นสะเทือนแบบ Unsupervised โดยไม่ต้องบอก Label 
    """
    # ใช้งาน Feature รวมกัน
    X = df[['rms_velocity_mms', 'max_g', 'min_g']].values
    
    # กำหนด contamination ต่ำๆ คือคิดว่าข้อมูลมี Anomaly ส่วนน้อย
    model = IsolationForest(contamination=0.1, random_state=42)
    df['anomaly_iso_forest'] = model.fit_predict(X) 
    
    # 1 แปลว่า Normal, -1 แปลว่า Anomaly
    
    # คำนวณความแม่นยำ (Accuracy) โดยเปรียบเทียบกับ Ground Truth (ISO Zone C & D)
    acc = accuracy_score(df['True_Anomaly'], df['anomaly_iso_forest'])
    
    return df, model, acc

# =========================================================================
# 3. Evaluation & Visualization
# =========================================================================
def display_evaluation_plots(df):
    fig = plt.figure(figsize=(16, 6))
    
    # ---------------------------------------------------------
    # กราฟ: Time-Series ของ RMS ขนานกับ ISO 10816-3 Thresholds 
    # ---------------------------------------------------------
    ax1 = plt.subplot(1, 1, 1)
    
    # แรเงาบอกเขต Zone ของ ISO
    ax1.axhspan(0, 1.12, color='mediumseagreen', alpha=0.3, label='Zone A (Normal)')
    ax1.axhspan(1.12, 2.8, color='cornflowerblue', alpha=0.3, label='Zone B (Satisfactory)')
    ax1.axhspan(2.8, 7.1, color='orange', alpha=0.3, label='Zone C (Warning)')
    ax1.axhspan(7.1, max(df['rms_velocity_mms'].max()+2, 10.0), color='salmon', alpha=0.3, label='Zone D (Danger)')
    
    ax1.plot(df['timestamp'], df['rms_velocity_mms'], color='k', linewidth=1.5, alpha=0.6, label='Velocity RMS (mm/s)')
    
    # กำหนดเครื่องหมาย (Marker) แสดง Anomaly ที่พบโดย Isolation Forest
    anomalies = df[df['anomaly_iso_forest'] == -1]
    if not anomalies.empty:
        ax1.scatter(anomalies['timestamp'], anomalies['rms_velocity_mms'], 
                    color='red', edgecolor='black', marker='X', s=120, zorder=5, label='Isolation Forest (Anomaly)')
        
    ax1.set_title("Vibration Trend vs ISO 10816-3 Thresholds & Isolation Forest Anomalies", fontsize=15, fontweight='bold')
    ax1.set_ylabel("RMS Velocity (mm/s)")
    ax1.set_xlabel("Timestamp")
    ax1.legend(loc='upper right', bbox_to_anchor=(1.15, 1))

    plt.tight_layout()
    # เปิดโชว์และคอมไพล์ลงไฟล์
    output_png = 'predictive_maintenance_report.png'
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"\n=> สร้าง Visualization กราฟเปรียบเทียบเรียบร้อย รูปภาพถูกบันทึกมาที่ '{output_png}'\n")

# =========================================================================
# Main Execution Flow
# =========================================================================
if __name__ == "__main__":
    current_dir = "."
    data_dir = os.path.join(current_dir, "data") # พาธของโฟลเดอร์สำหรับทำโฟลเดอร์รันในรูปแบบ Script
    
    print(10*"=" + " ISOLATION FOREST ANOMALY DETECTION " + 10*"=")
    print("1. Data Preprocessing & Pipeline Bootstrapping...")
    df = load_and_preprocess_data(data_dir)
    
    if df.empty:
        print("Dataset ว่างเปล่า กรุณาตรวจสอบว่ามีไฟล์ '*.txt' ในโฟลเดอร์ ./data หรือไม่")
    else:
        print(f"-> อ่าน Data และแปลงไฟล์ทั้งหมด ขยาย Feature ชุดเวลาได้: {len(df)} รายการ\n")
        
        print("2. Modeling with Isolation Forest...")
        df, if_model, accuracy_if = run_isolation_forest(df)
        
        # ดึงลิสต์ของ Data ที่ผิดปกติ (Anomaly) ที่พบโดย Isolation Forest
        anomalies_df = df[df['anomaly_iso_forest'] == -1]
        anomaly_count = len(anomalies_df)
        
        print("\n3. Visualizing Performance & Exporting...")
        display_evaluation_plots(df)
        
        # Summary Evaluation Metrics Console View
        print("="*60)
        print("Metrics Comparison Summary:")
        print(f" - โมเดลที่ใช้                      : Isolation Forest")
        print(f" - ความแม่นยำ (อิงเกณฑ์ ISO 10816-3): {accuracy_if * 100:.2f}%")
        print(f" - จำนวนข้อมูลผิดปกติทั้งหมด       : {anomaly_count} / {len(df)} สัญญาณ")
        print("="*60)
        
        # แสดงรายการที่ผิดปกติ
        if anomaly_count > 0:
            print(f"\n🚨 รายการค่าความสั่นสะเทือนที่เป็น Anomaly (รวม {anomaly_count} จุด):")
            # โชว์ข้อมูลที่สำคัญ
            display_cols = ['timestamp', 'rms_velocity_mms', 'Status']
            print('-'*60)
            print(anomalies_df[display_cols].rename(columns={
                'timestamp': 'Date/Time',
                'rms_velocity_mms': 'RMS Velocity (mm/s)',
                'Status': 'ISO 10816-3 Status'
            }).to_string(index=False))
            print('-'*60)
        else:
            print("\n✅ ไม่พบความผิดปกติใน Dataset นี้")
            
        print("\nสถานะ: สร้างโมเดลและทำงานเสร็จสมบูรณ์")
