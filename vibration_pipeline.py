import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime
from sklearn.ensemble import IsolationForest
import warnings

warnings.filterwarnings('ignore')

# ตั้งค่าให้กราฟแสดงผลสวยงาม (Professional Style)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("colorblind")

# ==============================================================================
# 1. Data Parsing & Preprocessing (การจัดการไฟล์และแปลงรูปร่างข้อมูล)
# ==============================================================================
def parse_vibration_file(filepath):
    """
    ฟังก์ชันสำหรับอ่านไฟล์ .txt เพื่อสกัดข้อมูล Header และดึงตาราง Amplitude
    คืนค่าเป็น Dictionary หรือ None หากไฟล์ไม่ถูกต้อง
    """
    equipment = None
    meas_point = None
    date_time_str = None
    
    # เพื่อเก็บเฉพาะค่าแท้จริงของ Amplitude ทิ้งคอลัมน์ Time ไป (เนื่องจากเราวิเคราะห์ใน Time-domain ทั่วไป)
    # แต่ถ้าต้องการเก็บทั้งหมดไว้คู่กันก็สามารถทำเป็น List(Tuple(time, amp)) ได้
    # จากบรีฟ: ให้ Flatten แต่จุดประสงค์คือคำนวณสถิติจาก Amplitude
    amplitudes = []
    
    is_data_section = False
    
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                    
                # -- ดึงข้อมูลจากส่วน Header --
                if line.startswith('Equipment:'):
                    # แยกคำหลัง Equipment:
                    equipment = line.split('Equipment:')[1].strip()
                elif line.startswith('Meas. Point:'):
                    meas_point = line.split('Meas. Point:')[1].strip()
                elif line.startswith('Date/Time:'):
                    # ดึงเวลาออกมาด้วย Regex
                    match = re.search(r'Date/Time:\s+([0-9]{2}-[a-zA-Z]{3}-[0-9]{2}\s+[0-9]{2}:[0-9]{2}:[0-9]{2})', line)
                    if match:
                        date_time_str = match.group(1)
                
                # -- เจอเส้นประ 8 ขีดแปลว่ากำลังเข้าสู่ส่วนข้อมูล Data --
                elif line.startswith('---------'):
                    is_data_section = True
                    continue
                
                # -- กำลังอ่านข้อมูลในตาราง --    
                elif is_data_section:
                    # 1 บรรทัดมีการเรียง Time และ Amplitude สลับกันสูงสุด 4 คู่ (8 คอลัมน์)
                    parts = line.split()
                    
                    # วนลูปอ่านข้อมูลทีละคู่ (Time, Amplitude)
                    # เราสนใจเฉพาะคอลัมน์ Amplitude (คือ index ขี้ คือ 1, 3, 5, 7)
                    for i in range(1, len(parts), 2):
                        val_str = parts[i]
                        # ข้ามค่าที่เป็นเพียงจุด . (ขยะหรือ empty)
                        if val_str == '.':
                            continue
                        try:
                            # แปลงให้เป็น Float เสมอ
                            amp_g = float(val_str)
                            amplitudes.append(amp_g)
                        except ValueError:
                            # ข้ามตัวอักษรขยะไป
                            pass
                            
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None
        
    if not amplitudes or not date_time_str:
        return None
        
    # แปลง Date/Time ให้เป็น Datetime object ของ Pandas
    try:
        dt = datetime.strptime(date_time_str, '%d-%b-%y %H:%M:%S')
    except Exception:
        dt = None
        
    return {
        'Date': dt,
        'Equipment': equipment,
        'Meas_Point': meas_point,
        'Raw_Amplitudes': np.array(amplitudes)
    }

# ==============================================================================
# 2. Feature Engineering (การสร้างตัวแปรเพื่อใช้เทรนโมเดล)
# ==============================================================================
def create_dataset_pipeline(data_folder):
    """
    วนลูปอ่านไฟล์ทั้งหมดในโฟลเดอร์ ค้นหาข้อมูลและคำนวณ Feature (RMS, Peak, Crest Factor)
    คืนเป็น DataFrame โดยที่ 1 แถว เท่ากับ 1 ไฟล์
    """
    all_files = glob.glob(os.path.join(data_folder, "*.txt"))
    records = []
    
    print(f"กำลังประมวลผลไฟล์ทั้งหมด {len(all_files)} ไฟล์ ในโฟลเดอร์ {data_folder} ...")
    
    for f in all_files:
        parsed_data = parse_vibration_file(f)
        if parsed_data and parsed_data['Date'] is not None:
            raw_amp = parsed_data['Raw_Amplitudes']
            
            # --- คำนวณค่าสถิติจากสัญญาณ Waveform (Time-domain) ---
            # 1. Overall RMS: รากที่สองของค่าเฉลี่ยของกำลังสอง
            rms = np.sqrt(np.mean(raw_amp**2))
            
            # 2. Peak Value: ค่าสัมบูรณ์ที่สูงที่สุดของสัญญาณ
            peak = np.max(np.abs(raw_amp))
            
            # 3. Crest Factor: อัตราส่วนระหว่าง Peak ต่อ RMS สะท้อนพฤติกรรมการกระแทกแบบเฉียบพลัน
            crest_factor = peak / rms if rms > 0 else 0
            
            records.append({
                'Date': parsed_data['Date'],
                'Equipment': parsed_data['Equipment'],
                'Meas_Point': parsed_data['Meas_Point'],
                'RMS': rms,
                'Peak': peak,
                'Crest_Factor': crest_factor,
                'File': os.path.basename(f)
            })
            
    df = pd.DataFrame(records)
    # เรียงลำดับข้อมูลตามวันที่
    if not df.empty:
        df.sort_values(by='Date', inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df

# ==============================================================================
# 3. Isolation Forest Modeling (เทรน 1 โมเดล ต่อ 1 เครื่องจักร)
# ==============================================================================
def train_anomaly_models_per_equipment(df):
    """
    แบ่งกลุ่ม DataFrame เพื่อเทรนโมเดล Isolation Forest แยกตาม `Equipment`
    """
    # สำเนา Dataset จะได้ไม่กระทบข้อมูลจริง
    results_df = df.copy()
    results_df['Anomaly_Status'] = 1 # 1 คือ ปกติ (Normal) ไว้ก่อน
    
    # อุปกรณ์ทั้งหมดที่ไม่ซ้ำ
    equipments = results_df['Equipment'].unique()
    models = {}
    
    for eq in equipments:
        # ฟิลเตอร์เฉพาะข้อมูลของเครื่องจักรชุดนี้
        idx = results_df['Equipment'] == eq
        eq_data = results_df.loc[idx]
        
        # Features 3 ตัวที่จะใช้
        X = eq_data[['RMS', 'Peak', 'Crest_Factor']].values
        
        # ถ้าระยะเวลาหรือไฟล์มีน้อยเกินไป โมเดลอาจจะ Predict ทุกอย่างเป็นปกติหมด
        # Isolation Forest: ให้ contamination 'auto' เพื่อหา outlier ห่างไกล หรืออาจเซ็ตสัดส่วนเอง
        # บังคับอย่างน้อยตั้ง contamination เล็กน้อยเพื่อให้ตรวจเจอบ้างในข้อมูลจริง
        contamination = 0.1 if len(eq_data) > 5 else 0.2
        model = IsolationForest(contamination=contamination, random_state=42)
        
        try:
            # Train model แยกตามเครื่องจักร
            model.fit(X)
            # Predict: 1 = Normal, -1 = Anomaly
            preds = model.predict(X)
            
            # กรอกผลลัพธ์ลงในผลลัพธ์รวม
            results_df.loc[idx, 'Anomaly_Status'] = preds
            models[eq] = model
            
        except Exception as e:
            print(f"ข้ามเครื่องจักร {eq} เนื่องจากข้อมูลไม่เพียงพอ หรือ Error: {e}")
            
    return results_df, models

# ==============================================================================
# 4. Visualization & Trend Report
# ==============================================================================
def visualize_trends_and_anomalies(df):
    """
    พล็อตแนวโน้มของค่าความสั่นสะเทือนของ 1 `Equipment` ลง 1 กราฟ
    และแบ่งแถบโซนสีเตือนภัย ตามสถิติ(ค่าเฉลี่ย, SD) ของแต่ละอุปกรณ์
    พร้อมจุดเครื่องหมาย X สีแดง เมื่อเกิด Anomaly
    """
    equipments = df['Equipment'].unique()
    
    for eq in equipments:
        eq_data = df[df['Equipment'] == eq].copy()
        # ข้ามหากเครื่องจักรมีข้อมูลแค่ 1 จุด จะพล็อต Trend เป็นเส้นยาก
        if len(eq_data) < 2:
            continue
            
        # การจัดแกนเวลา 
        x_dates = eq_data['Date'].values
        y_rms = eq_data['RMS'].values
        anomalies = eq_data[eq_data['Anomaly_Status'] == -1]
        
        # ---- คำนวณค่าสถิติสำหรับ Zone Thresholds แทนเกณฑ์ตายตัว ----
        mean_rms = np.mean(y_rms)
        std_rms = np.std(y_rms)
        
        # ขอบเขตสีเหลือง (เฝ้าระวัง) ให้เริ่มจากค่า Mean + 1 Standard Deviation (SD)
        yellow_thresh = mean_rms + (1.0 * std_rms)
        # ขอบเขตสีแดง (อันตราย) ให้เริ่มจากค่า Mean + 2 Standard Deviation (SD)
        red_thresh = mean_rms + (2.0 * std_rms)
        # ตัวบนสุดของกราฟเพื่อให้ครอบคลุมจุดแรเงา Zone แดง
        upper_bound = max(y_rms.max() * 1.5, red_thresh * 1.5)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # 1. แรเงาพื้นหลัง (Background zones)
        # โซนสีเขียว (ปกติ) : 0 ถึง Yellow Threshold
        ax.axhspan(0, yellow_thresh, color='#b2df8a', alpha=0.3, label='Normal Zone (Mean+1SD)')
        # โซนสีเหลือง (เฝ้าระวัง) : Yellow Threshold ถึง Red Threshold
        ax.axhspan(yellow_thresh, red_thresh, color='#fdbf6f', alpha=0.3, label='Warning Zone (Mean+2SD)')
        # โซนสีแดง (อันตราย) : Red Threshold เป็นต้นไป
        ax.axhspan(red_thresh, upper_bound, color='#fb9a99', alpha=0.3, label='Danger Zone')
        
        # 2. พล็อตเส้นกราฟปกติ (Trendy Line)
        ax.plot(x_dates, y_rms, color='#1f78b4', marker='o', linestyle='-', linewidth=2, markersize=6, label='RMS Trend')
        
        # 3. สร้างจุดมาร์ค Marker X ขนาดใหญ่สีแดงเมื่อเป็น Anomaly
        if not anomalies.empty:
            ax.scatter(anomalies['Date'].values, anomalies['RMS'].values, 
                       color='red', marker='X', s=200, zorder=5, edgecolors='black', label='Discovered Anomaly (-1)')
            
        # 4. ตกแต่งกราฟ
        ax.set_title(f"Vibration Trend & Anomaly Detection\nEquipment: {eq}", fontsize=14, fontweight='bold')
        ax.set_xlabel('Date / Time', fontsize=12)
        ax.set_ylabel('Amplitude RMS (G-s)', fontsize=12) # ถึงแม้จะเป็น G-s แต่เป็นสถิติลักษณะ Machine เฉพาะ
        ax.set_ylim(0, upper_bound)
        
        # แสดงวันที่บนแกน X ให้สวยงาม
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b-%y %d'))
        fig.autofmt_xdate(rotation=45) # เอียงมุมสวยงาม
        
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        plt.tight_layout()
        
        # บันทึกรูปกราฟต่อเครื่องจักร 1 อัน
        # จัดการอักษรชื่อเครื่องจักรที่เป็นอักขระพิเศษ
        safe_eq_name = re.sub(r'[^A-Za-z0-9]+', '_', eq)
        plt.savefig(f"Trend_{safe_eq_name}.png", dpi=200)
        plt.close(fig) # ปิดฟิกเกอร์ป้องกันเปลืองแรม
        print(f"สร้างรูปกราฟ Report สำหรับ: {eq} (เซฟเป็นพล็อตภาพ Trend_{safe_eq_name}.png)")

# ==============================================================================
# Script Execution
# ==============================================================================
if __name__ == "__main__":
    # ระบุพาร์ทที่ไฟล์ .txt ตัวอย่างของเราถูกเก็บอยู่
    target_folder = "./data"
    
    print("="*60)
    print(" PIPELINE: ISO-THEMED VIBRATION REPORT & ISOLATION FOREST")
    print("="*60)
    
    # ขั้นที่ 1-2: ค้นหา สร้าง Feature
    df_pipeline = create_dataset_pipeline(target_folder)
    
    if df_pipeline.empty:
        print(f"[!] ตรวจไม่พบไฟล์ .txt ที่ใช้การได้ใน '{target_folder}'")
    else:
        print("\nตัวอย่างข้อมูล 1 Row = 1 File ที่สกัดออกมาได้ (Feature Matrix):")
        print(df_pipeline[['Date', 'Equipment', 'RMS', 'Peak', 'Crest_Factor']].head())
        print(f"\nรวมข้อมูลทั้งหมด {len(df_pipeline)} แถว (ไฟล์) จาก {df_pipeline['Equipment'].nunique()} อุปกรณ์\n")
        
        # ขั้นที่ 3: Group เทรนโมเดลจับผิด Outlier
        print(">> กำลังเทรน Isolation Forest ย่อยทีละอุปกรณ์ตามเครื่องจักร ...")
        df_results, eq_models = train_anomaly_models_per_equipment(df_pipeline)
        
        cnt_anom = len(df_results[df_results['Anomaly_Status'] == -1])
        print(f">> [เสร็จสิ้น] ตรวจพบ Anomaly รวมทั้งระบบ: {cnt_anom} จุด\n")
        
        # ขั้นที่ 4: พล็อตกราฟแจกเครื่องจักร อิงตรรกะ SD แถบสี
        print(">> กำลังสร้างกราฟ Visualization ย่อยทีละเครื่องจักร อิงเกณฑ์ทางสถิติของตัวเอง...")
        visualize_trends_and_anomalies(df_results)
        
        # บันทึกเป็น CSV (กรณีผู้ใช้อยากได้ไฟล์ชีตสรุป)
        csv_file = "vibration_results.csv"
        df_results.to_csv(csv_file, index=False)
        print(f"\n[OK] ส่งออกไฟล์สรุปทั้งหมดเป็นชีต: {csv_file}")
        print("การทำงานเสร็จสิ้นทั้งหมด.")
