import pandas as pd
import numpy as np
import datetime 
import datetime, timedelta


print("="*50)
print("MEMBUAT DATA SINTETIS UJIAN")
print("="*50)

# set random seed biar hasilnya konsisten
np.random.seed(42)

#jumlah siswa dan soal
n_siswa = 100
n_soal = 20

#1. data identitas siswa
nama_depan = ['Ahmad', 'Budi', 'Citra', 'Dewi', 'Eka', 'Farhan', 'Gita', 'Hendra', 'Indah', 'Joko',
              'Kartika', 'Lukman', 'Maya', 'Nanda', 'Oscar', 'Putri', 'Qois', 'Rina', 'Siti', 'Tono', 
               'Umi', 'Vina', 'Wawan', 'Xena', 'Yusuf', 'Zahra']


kelas = ['XII IPA 1', 'XII IPA 2', 'XII IPS 1', 'XII IPS 2']

data = {
    'nama': [f"{np.random.choice(nama_depan)}" for _ in range(n_siswa)],
    'nisn': [f'{np.random.randint(1000000000, 999999999999)}' for _ in range(n_siswa)],
    'kelas': np.random.choice(kelas, n_siswa),
    }

# 2. data waktu ujian (mulai jam 08:00)
waktu_mulai = datetime.strptime('08:00:00', '%H:%M:%S')
data['waktu_mulai'] = [waktu_mulai.strftime('%H:%M:%S') for _ in range(n_siswa)]

#durasi pengerjaan (menit)
durasi_menit = []
for i in range(n_siswa):
    if i < 20: #kelompok curang tinggi : ngerjain terlalu cepat
        durasi = np.random.randint(20, 35)
    elif i < 45: #kelompok lambat (kemungkinan tidak curang atau lambat)
        durasi =  np.random.randint(45, 65)
    else:
        durasi = np.random.randint(65, 90)
    durasi_menit.append(durasi)

data['durasi']