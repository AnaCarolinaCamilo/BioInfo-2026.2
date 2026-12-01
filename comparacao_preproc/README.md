# Comparação de pré-processamento (espectrograma)

Avaliação preliminar das opções de representação tempo-frequência para os grupos de CNN e Transformer, com regras contra vazamento de dados. Rodada só com R2 e R7 (24 sessões de teste, 86 min de sinal), a partir da saída do SPARQ (`_downsample.npy`, 1 kHz, 16 canais, ruído = NaN).

## Representações testadas

Todas usam a mesma grade de tempo (uma coluna a cada 0,25 s) e a mesma regra: uma coluna só vale se o trecho de sinal que ela usa não tem nenhum NaN. A máscara do SPARQ é a mesma para todos os canais, então as janelas saem sincronizadas. Faixa de 1 a 110 Hz sem 55–65 Hz (notch). Exemplo = 4 s seguidos de colunas válidas (16 colunas).

| Nome | O que é | Exemplo (canal × freq × tempo) | Tamanho | Tempo/sessão | Sinal aproveitado |
|---|---|---|---|---|---|
| A1 STFT 1 s | Hann de 1 s, resolução de 1 Hz (mesma janela do Welch da Joyce) | 16 × 99 × 16 | 99 KB | 0,1 s | 54% |
| A2 STFT 0,5 s | Hann de 0,5 s, resolução de 2 Hz (proposta do pitch CNN-LSTM) | 16 × 50 × 16 | 50 KB | 0,05 s | 57% |
| B1 Morlet DeepInsight | Morlet w0=6, 2 frequências por oitava a partir de 2 Hz, potência | 16 × 11 × 16 | 11 KB | 1,1 s | 51% |
| B2 Morlet denso | Igual ao B1 com 8 frequências por oitava | 16 × 45 × 16 | 45 KB | 4,3 s | 51% |
| C Banco log | A1 resumido em bandas espaçadas em log (formato dos modelos de áudio) | 16 × 49 × 16 | 49 KB | 0,1 s | 54% |

O Morlet perde mais sinal porque as bordas de cada trecho limpo ficam contaminadas (cone de influência) e os trechos limpos são curtos. O B1 fiel ao DeepInsight fica com só 11 frequências e um buraco entre 45 e 90 Hz, já que 64 Hz cai no notch.

Duração da janela (A1): 2 s aproveita 61% do sinal, 4 s aproveita 54%, 10 s aproveita 38%. Com 10 s algumas sessões do R2 ficam com 1 a 3 exemplos.

## Regras contra vazamento usadas

- Nenhuma janela atravessa NaN.
- Normalização calculada só com os dados de treino de cada fold (ou por rato, sem usar rótulo).
- Divisão de treino e teste por rato (LORO), comparada com divisões que vazam.
- Previsão final por sessão por voto das janelas.

Classificador de teste: regressão logística sobre o espectro médio de cada janela. Não é o modelo final. Serve só para comparar as representações e as divisões com a mesma régua. Tarefa provisória: 50% vs 75% (a mesma da Joyce), enquanto os rótulos de lembrou/não lembrou não chegam.

## Resultados

**1. Cada sessão tem uma assinatura forte.** Treinando com a primeira metade de cada sessão e testando com a segunda, o modelo acerta qual é a sessão (entre 24) em 36% a 44% das janelas. O acaso seria 4%. Isso vale para todas as representações. Por isso, janelas da mesma sessão no treino e no teste geram vazamento.

**2. O tipo de divisão muda tudo.** AUC por janela no 50% vs 75%, representação A1:

| Divisão | Normalização pelo treino | Normalização por rato |
|---|---|---|
| Aleatória entre janelas | 0,96 | 0,96 |
| Blocos de tempo dentro da sessão (como no DeepInsight) | 0,95 | 0,96 |
| Deixa uma sessão de fora | 0,48 | 0,91 |
| Deixa um rato de fora | 0,72 | 0,83 |

**3. Deixar só a sessão de fora também vaza.** Cada condição de cada rato foi gravada num dia diferente. Com uma sessão de fora, as outras sessões do mesmo dia ficam no treino. Teste com pares de condições (A1, normalização por rato, AUC por janela):

| Par | Deixa sessão de fora | Deixa rato de fora |
|---|---|---|
| NOR vs 25% | 0,98 | 0,48 |
| NOR vs 50% | 0,96 | 0,48 |
| NOR vs 75% | 0,97 | 0,48 |
| 25% vs 50% | 0,74 | 0,55 |
| 25% vs 75% | 0,88 | 0,63 |
| 50% vs 75% | 0,91 | 0,83 |

Qualquer par se separa quando a sessão sai sozinha, o que indica que o modelo reconhece o dia e não a condição. Com o rato de fora quase tudo cai para o acaso. O 0,83 do 50% vs 75% vem de 12 sessões de 2 ratos e não deve ser levado a sério ainda.

**4. Z-score dentro de cada sessão apaga o sinal.** Normalizando cada sessão por ela mesma, todas as divisões honestas dão exatamente 0,5. Se o rótulo é por sessão, essa normalização remove justamente a diferença entre sessões. A normalização por rato (usando todas as sessões do rato, sem rótulo) foi a que funcionou melhor.

**5. Entre as representações, a diferença é pequena.** Com rato de fora e normalização por rato, AUC: A1 0,83, A2 0,81, C 0,78, B1 0,77, B2 0,75. Com 2 ratos essa diferença está dentro do ruído. O B1 exatamente como no DeepInsight (potência sem log, mediana e MAD do treino) deu 0,60.

## Proposta para o grupo

- Representação padrão: STFT em dB (A1 ou A2), salva por sessão inteira como matriz canal × frequência × coluna, junto com a máscara de colunas válidas e os metadados. Cada grupo corta as janelas e normaliza do seu jeito a partir disso.
- Normalização: por rato ou com estatísticas só do treino, nunca z-score dentro da sessão.
- Validação: deixar um rato de fora. Deixar sessão de fora não basta, porque as sessões do mesmo dia se parecem.
- Janela de 2 a 4 s. Acima disso perdemos muito dado.
- Morlet fica como variante para testar depois: custa de 10 a 40 vezes mais tempo, aproveita menos sinal e não ganhou aqui.
- O formato C não precisa ser outro padrão. O grupo de Transformer gera a partir do A1 se for usar modelo pré-treinado de áudio.

## Limitações

- Só 2 ratos. Os números de LORO vão mudar com os outros ratos.
- O classificador olha o espectro médio da janela. Ele não testa a estrutura temporal que a CNN e o Transformer vão usar.
- A tarefa 50% vs 75% é provisória. O rótulo de lembrou/não lembrou pode ter outra relação com os dias.
- Supõe que o canal N é a mesma região em todos os ratos. Falta o mapa canal → sub-região.

## Como rodar com os seus ratos

Os dados precisam estar no formato da pasta de entrega do SPARQ (o mesmo do Drive):

```
saida_preprocessamento/<rato>/<cond>/<rato>__<sessao>/<sessao>_downsample.npy
saida_preprocessamento/<rato>/<cond>/<rato>__<sessao>/<sessao>_downsample.json
```

Na raiz do repositório:

```
uv sync
uv run python comparacao_preproc/avaliar.py construir avaliar
```

Para usar outra pasta de dados ou salvar o cache em outro disco:

```
uv run python comparacao_preproc/avaliar.py construir avaliar --dados /caminho/saida_preprocessamento --cache /outro/disco/cache
```

- `construir` gera os exemplos de cada representação em `comparacao_preproc/cache/` (uns 175 MB para 24 sessões). Se trocar ou adicionar ratos, apague essa pasta antes, porque ela não é refeita sozinha.
- `avaliar` grava os números em `comparacao_preproc/resultados/resultados.json` e imprime um resumo.
- Os resultados acima são do R2 e R7. Com um rato só, as divisões por rato e por sessão aparecem como `None`, porque precisam de pelo menos dois ratos ou de mais de uma sessão de cada classe. O ideal é rodar juntando os ratos de todo mundo.
- O Morlet denso (B2) é a parte mais lenta, uns 5 s por sessão.

Arquivos:

- `representacoes.py`: as transformadas (STFT, Morlet, banco log) e o corte em janelas sem NaN.
- `avaliar.py`: gera os exemplos e roda as comparações de divisão, normalização e assinatura de sessão.
