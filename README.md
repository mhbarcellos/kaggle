# Classificação de resíduos com Teachable Machine

Este projeto foi montado para classificar imagens de resíduos em duas categorias: `organic` e `recyclable`.

A ideia aqui é simples: o modelo foi treinado no Teachable Machine, a parte de uso ficou disponível em uma aplicação web com TensorFlow.js e a validação foi feita em Python, usando o conjunto de teste do próprio dataset.

## Sobre o dataset

O dataset já está organizado dentro do projeto, na pasta `archive/DATASET/`, com divisão entre treino e teste.

Mapeamento das classes usado no projeto:

- `O` -> `organic`
- `R` -> `recyclable`

Estrutura do dataset:

- `archive/DATASET/TRAIN/O`
- `archive/DATASET/TRAIN/R`
- `archive/DATASET/TEST/O`
- `archive/DATASET/TEST/R`

## Tecnologias usadas

- Teachable Machine
- TensorFlow.js
- HTML, CSS e JavaScript
- Python 3.12
- `tf_keras`
- scikit-learn
- matplotlib
- Pillow

## Estrutura do projeto

```text
archive/
`-- DATASET/
    |-- TRAIN/
    |   |-- O/
    |   `-- R/
    `-- TEST/
        |-- O/
        `-- R/

avaliacao/
|-- metricas.py
`-- matriz_confusao.png

modelo/
|-- keras_model.h5
|-- labels.txt
|-- metadata.json
|-- model.json
`-- weights.bin

web/
|-- index.html
|-- script.js
`-- style.css
```

## Como rodar a aplicação web

Com um servidor local aberto na raiz do projeto, a interface web carrega o modelo exportado em TensorFlow.js a partir da pasta `modelo/`.

No terminal:

```powershell
py -m http.server 8000
```

Depois, abra no navegador:

```text
http://localhost:8000/web/
```

## Como rodar a avaliação em Python

A avaliação usa o modelo exportado em Keras (`modelo/keras_model.h5`) e o conjunto de teste em `archive/DATASET/TEST`.

No Windows, os comandos são estes:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r avaliacao/requirements.txt
python -m pip install tf_keras~=2.21
python avaliacao/metricas.py
```

Ao executar o script, ele:

- localiza automaticamente o dataset em `archive/DATASET`
- lê as imagens de `TEST/O` e `TEST/R`
- aplica o pré-processamento esperado pelo Teachable Machine
- calcula as métricas
- salva a matriz de confusão em `avaliacao/matriz_confusao.png`

## Resultados finais

Com o modelo atual, os resultados obtidos foram:

- Acurácia: `0.8830`
- Precisão (macro): `0.8839`
- Recall (macro): `0.8786`
- F1-score (macro): `0.8807`

Matriz de confusão:

```text
[[1285 116]
 [178 934]]
```

Arquivo gerado com a matriz:

- `avaliacao/matriz_confusao.png`

## Resumo rápido

Se você quiser testar a aplicação no navegador, use a pasta `web/`.

Se quiser reproduzir a avaliação do modelo com as métricas finais, rode `avaliacao/metricas.py`.

Os arquivos do modelo ficam todos em `modelo/`, e o dataset usado neste projeto está em `archive/DATASET/`.
