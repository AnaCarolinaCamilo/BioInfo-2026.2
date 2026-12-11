"""Configuração do modelo lembrou × não lembrou. Mudar aqui muda todos os modelos; o cache se invalida sozinho."""
import os
from pathlib import Path

from utils.modelo_lembrou import espectro as rep

# Raiz do repositório (a pasta com utils/); BIOINFO_BASE_DIR força outra
RAIZ = Path(os.environ.get("BIOINFO_BASE_DIR") or Path(__file__).resolve().parents[2])

# Entradas
DADOS = RAIZ / "dados_sparq_mat"          # <rato>/<cond>_lfp/<sessao>.mat + SPARQ_results/ (sessões A e T; dados.baixar())
ROTULOS = RAIZ / "dados" / "discrimina_por_sessao.xlsx"          # lembrou = D2 > 0 (D2 da sessão de teste)
MAPA_CANAIS = RAIZ / "dados" / "saida_canais" / "mapa_canais_mat.csv"   # linha do .mat de cada eletrodo físico

# Saídas (não versionadas)
CACHE = RAIZ / "saida_modelo_lembrou" / "cache"
RESULTADOS = RAIZ / "saida_modelo_lembrou" / "resultados"

# Representação: STFT Hann 1 s, dB, 1–110 Hz sem 55–65 Hz, uma coluna a cada 0,25 s
FS = rep.FS
HOP = rep.HOP
JANELA_STFT_S = 1.0
FMIN, FMAX, NOTCH = rep.FMIN, rep.FMAX, rep.NOTCH
N_ELETRODOS = 16

# Exemplo: 4 s = 16 colunas, sem atravessar ruído, sem sobreposição
N_COLS = 16

# Mapa canal -> sub-região (provisório, vindo do notebook do Pedro; origem a confirmar). Índices 0-based.
AREAS = {"DGV": range(0, 6), "CA3b": range(6, 8), "CA3c": range(8, 10), "DGD": range(10, 16)}
BANDAS = {"delta": (1, 4), "teta": (4, 12), "beta": (12, 30), "gama_baixo": (30, 55), "gama_alto": (65, 111)}

# Configuração do modelo entregue (M1), fixada antes de rodar; nada é ajustado olhando o rato de teste.
# Corte em 95 Hz: o Pedro mostrou que 100–110 Hz (borda do filtro / harmônico) identifica o rato, não a memória.
FMAX_MODELO = 95
NORMALIZACAO = "rato"          # z-score por eletrodo × frequência com todas as sessões do rato (sem rótulo)
C_LOGISTICA = 0.1
TETA_CONTROLE = (6, 10)        # controle positivo: +6 dB nessa faixa, 1 s por janela, só nas sessões "Sim"
N_BOOT = 2000
N_PERM = 1000
EPOCAS, LOTE, LR, DECAIMENTO, P_DROPOUT_CANAL = 10, 64, 1e-3, 1e-2, 0.25   # CNN (fase de aprimoramento)
SEMENTES = (0, 1)

# Tudo que, se mudar, exige recalcular o cache
PARAMETROS_CACHE = dict(FS=FS, HOP=HOP, JANELA_STFT_S=JANELA_STFT_S, FMIN=FMIN, FMAX=FMAX,
                        NOTCH=list(NOTCH), N_ELETRODOS=N_ELETRODOS, versao=1)
