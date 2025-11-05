import mysql.connector
from mysql.connector import errorcode

try:
    # Koneksi ke server MySQL
    db_initial = mysql.connector.connect(
        host="localhost",
        user="root",
        password=""
    )
    cursor_initial = db_initial.cursor()
    
    # Perintah untuk membuat database
    cursor_initial.execute("CREATE DATABASE IF NOT EXISTS rumah_sakit")
    
    print("Database 'rumah_sakit' berhasil dibuat atau sudah ada.")
    
    # Tutup koneksi awal
    cursor_initial.close()
    db_initial.close()

except mysql.connector.Error as err:
    print(f"Error saat koneksi awal atau membuat DB: {err}")
    exit() 

try:
    # db connection to rumah sakit
    mydb = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="rumah_sakit"
    )
    mycursor = mydb.cursor()
    
    # create tabel
    CREATE_TABLE_DOCTOR = """
    CREATE TABLE IF NOT EXISTS doctor_schedules (
        id INT AUTO_INCREMENT PRIMARY KEY,
        doctor_name VARCHAR(255) NOT NULL,
        spesialisasi VARCHAR(255) NOT NULL,
        available_slots TEXT
    );
    """

    CREATE_TABLE_APPOINTMENT = """
    CREATE TABLE IF NOT EXISTS appointments (
        id INT AUTO_INCREMENT PRIMARY KEY,
        patient_name VARCHAR(255),
        doctor_name VARCHAR(255),
        appointment_date DATE,
        appointment_time TIME,
        status VARCHAR(50) DEFAULT 'confirmed' 
    )
    """

    CREATE_TABLE_OR_SCHEDULES = """
    CREATE TABLE IF NOT EXISTS or_schedules (
        id INT AUTO_INCREMENT PRIMARY KEY,
        room_id VARCHAR(50) NOT NULL, 
        room_type VARCHAR(255),
        booked_slots TEXT
    );
    """

    CREATE_TABLE_STAFF_SCHEDULES = """
    CREATE TABLE IF NOT EXISTS staff_schedules (
        id INT AUTO_INCREMENT PRIMARY KEY,
        staff_name VARCHAR(255) NOT NULL,
        role VARCHAR(100) NOT NULL,
        available_slots TEXT
    );"""

    CREATE_TABLE_SURGERY_REQUEST = """
    CREATE TABLE IF NOT EXISTS surgery_requests (
        id INT AUTO_INCREMENT PRIMARY KEY,
        patient_name VARCHAR(255),
        procedure_name VARCHAR(255),
        surgeon_name VARCHAR(255),
        urgency VARCHAR(50),
        status VARCHAR(50) DEFAULT 'PENDING',
        requirements_json TEXT
    )
    """

    mycursor.execute(CREATE_TABLE_DOCTOR)
    mycursor.execute(CREATE_TABLE_APPOINTMENT)
    mycursor.execute(CREATE_TABLE_OR_SCHEDULES)
    mycursor.execute(CREATE_TABLE_STAFF_SCHEDULES)
    mycursor.execute(CREATE_TABLE_SURGERY_REQUEST)
    
    print("Semua tabel berhasil dibuat atau sudah ada.")

    # --- Blok INSERT Data ---
    
    # Hapus data lama agar bisa dijalankan berulang kali (opsional, tapi bersih)
    try:
        mycursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        mycursor.execute("TRUNCATE TABLE doctor_schedules")
        mycursor.execute("TRUNCATE TABLE or_schedules")
        mycursor.execute("TRUNCATE TABLE staff_schedules")
        mycursor.execute("TRUNCATE TABLE surgery_requests")
        mycursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        print("Data lama di-TRUNCATE (dibersihkan).")
    except mysql.connector.Error as trunc_err:
        print(f"Gagal membersihkan data lama: {trunc_err}")


    INSERT_INTO_DOCTOR_SCHEDULES = """
    INSERT INTO doctor_schedules (doctor_name, spesialisasi, available_slots)
    VALUES 
        ('Dr. Budi, Sp.PD', 'Penyakit Dalam', '["2025-11-06 10:00", "2025-11-07 11:00"]'), 
        ('Dr. Siti, Sp.JP', 'Jantung', '["2025-11-06 09:00", "2025-11-08 14:00"]'), 
        ('Dr. Joko, Sp.BTKV', 'Bedah Jantung', '["2025-11-07 10:00", "2025-11-09 11:00"]'),
        ('Dr. Andi, Sp.OG', 'Kandungan', '["2025-11-06 13:00", "2025-11-08 15:00"]'),
        ('Dr. Sara, Sp.S', 'Saraf', '["2025-11-06 14:00", "2025-11-07 16:00"]');
    """

    INSERT_INTO_OR_SCHEDULES = """
    INSERT INTO or_schedules (room_id, room_type, booked_slots)
    VALUES 
        ('OR-001', 'Bedah Jantung', '["2025-11-06 08:00"]'),
        ('OR-002', 'Umum', '["2025-11-07 09:00"]');
    """

    INSERT_INTO_STAFF_SCHEDULES = """
    INSERT INTO staff_schedules (staff_name, role, available_slots)
    VALUES 
        ('Ana Staff', 'Perawat Bedah', '["2025-11-06", "2025-11-07", "2025-11-08"]'),
        ('Budi Staff', 'Perawat Bedah', '["2025-11-06", "2025-11-07", "2025-11-08"]'),
        ('Cici Staff', 'Anestesiologi', '["2025-11-06", "2025-11-07", "2025-11-08"]');
    """

    # --- INI ADALAH BLOK YANG BARU DITAMBAHKAN ---
    INSERT_INTO_SURGERY_REQUEST = """
    INSERT INTO surgery_requests (patient_name, procedure_name, surgeon_name, urgency, status)
    VALUES 
        ('Budi Santoso', 'Bedah Jantung Koroner', 'Dr. Joko, Sp.BTKV', 'Tinggi', 'PENDING'),
        ('Siti Aminah', 'Operasi Caesar', 'Dr. Andi, Sp.OG', 'Sedang', 'PENDING'),
        ('Agus Salim', 'Pengangkatan Tumor Otak', 'Dr. Sara, Sp.S', 'Tinggi', 'COMPLETED');
    """
    # -----------------------------------------------

    try:
        mycursor.execute(INSERT_INTO_DOCTOR_SCHEDULES)
        mycursor.execute(INSERT_INTO_OR_SCHEDULES)
        mycursor.execute(INSERT_INTO_STAFF_SCHEDULES)
        mycursor.execute(INSERT_INTO_SURGERY_REQUEST) # <-- BARIS BARU
        
        # Commit perubahan data ke database
        mydb.commit()
        print(f"Berhasil memasukkan data awal. Jumlah baris terpengaruh: {mycursor.rowcount}")
        
    except mysql.connector.Error as err:
        print(f"Gagal memasukkan data: {err}")
        mydb.rollback() # Batalkan jika ada error
    
    print(f"Skrip database 'rumah_sakit' selesai dieksekusi.")

    # Tutup koneksi
    mycursor.close()
    mydb.close()

except mysql.connector.Error as err:
    if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
        print("Error: Username atau password database salah.")
    elif err.errno == errorcode.ER_BAD_DB_ERROR:
        print("Error: Database 'rumah_sakit' tidak ditemukan.")
    else:
        print(f"Error MySQL lainnya: {err}")
except Exception as e:
    print(f"Terjadi error non-MySQL: {e}")