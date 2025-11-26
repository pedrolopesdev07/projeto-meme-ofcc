🎯 VISÃO GERAL
Problema
Sistema de detecção automática de memes manipulados usando Inteligência Artificial multimodal (imagem + texto) para combater desinformação visual.

Solução
Classificador binário que analisa simultaneamente características visuais e textuais para identificar conteúdo adulterado.

📁 ESTRUTURA DO PROJETO
text
projeto-meme/
│
├── 📊 Modelos Treinados/
│   ├── meme_classifier_final.h5          # Modelo principal
│   └── melhor_modelo.h5                  # Melhor versão
│
├── 🧠 Código Fonte/
│   ├── app_fixed.py                      # Aplicação web principal
│   ├── train_final.py                    # Treinamento do modelo
│   ├── create_manipulated_images_FIXED.py # Geração de dados
│   └── requirements.txt                  # Dependências
│
├── 📁 Dataset/
│   ├── memotion_dataset_7k/              # Dataset original
│   └── imagens_manipuladas/              # Imagens geradas
│
├── 📈 Resultados/
│   ├── metricas_finais.json              # Métricas de avaliação
│   ├── training_results.png              # Gráficos de treinamento
│   └── confusion_matrix.png              # Matriz de confusão
│
└── 📄 Documentação/
    ├── README.md                         # Esta documentação
    └── .gitignore                        # Arquivos ignorados
⚙️ TECNOLOGIAS UTILIZADAS
Backend & IA
Python 3.8+ - Linguagem principal

TensorFlow/Keras - Deep Learning

OpenCV/PIL - Processamento de imagens

Tesseract OCR - Extração de texto

Scikit-learn - Métricas e avaliação

Modelo de IA
MobileNetV2 - CNN para características visuais

Arquitetura Multimodal - Fusão imagem + texto

Transfer Learning - Aproveitamento de modelo pré-treinado

Frontend & Web
Flask - Framework web

HTML/CSS/JavaScript - Interface

Bootstrap 5 - Design responsivo

🧠 ARQUITETURA DO SISTEMA
Pipeline de Processamento
text
1. 📤 ENTRADA: Upload de imagem
   ↓
2. 🖼️ PRÉ-PROCESSAMENTO: 
   • Redimensionamento (224x224)
   • Normalização (0-1)
   • Conversão RGB
   ↓
3. 🔍 ANÁLISE MULTIMODAL:
   • VISUAL: MobileNetV2 → Características imagem
   • TEXTO: Tesseract OCR → Características texto
   ↓
4. 🎯 FUSÃO & CLASSIFICAÇÃO:
   • Combinação características
   • Classificador denso
   • Saída: Probabilidade (0-1)
   ↓
5. 📊 RESULTADO: 
   • Original (≤0.5) / Manipulado (>0.5)
   • Análise explicativa
Características Analisadas
Visuais:

Padrões de cor e saturação

Bordas e texturas

Artefatos de compressão

Consistência visual

Textuais:

Comprimento do texto

Número de palavras

Pontuação (!, ?)

Proporção maiúsculas

Padrões linguísticos

📊 DESEMPENHO DO MODELO
Métricas Principais
Métrica	Valor	Interpretação
Acurácia	70.4%	Precisão geral
Precisão	67.0%	Acerto nos positivos
Recall	80.4%	⭐ Detecta maioria dos manipulados
F1-Score	66.1%	Balanceamento
AUC	76.6%	Poder discriminativo
Dataset de Treinamento
3.000 exemplos balanceados

1.500 originais (Memotion Dataset)

1.500 manipulados (gerados artificialmente)

5 técnicas de manipulação por imagem

🚀 COMO USAR
Execução Local
bash
# 1. Clonar e configurar
git clone <url>
cd projeto-meme
python -m venv venv
venv\Scripts\activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Executar aplicação
python app_fixed.py

# 4. Acessar: http://localhost:5000
Uso da Interface
Acesse http://localhost:5000

Faça upload de imagem (arraste ou clique)

Aguarde processamento (5-10 segundos)

Veja resultado com análise detalhada

🛠 DESENVOLVIMENTO
Geração de Dados
python
# Técnicas de manipulação implementadas:
1. 📝 Adição de texto falso
2. 🎨 Alteração de cores/saturação  
3. 📉 Adição de ruído e compressão
4. ✂️ Recortes seletivos
5. 🔄 Distorções e rotações
Treinamento do Modelo
bash
# Comando para retreinar
python train_final.py

# Processo:
# 1. Carregamento e balanceamento
# 2. Extração de características
# 3. Treino com validação
# 4. Avaliação e métricas
# 5. Salvamento do modelo
📈 RESULTADOS E ANÁLISE
Pontos Fortes
✅ Alto recall (80%) - prioriza detecção de falsos

✅ Abordagem multimodal - análise completa

✅ Transparência - explica decisões

✅ Interface amigável - fácil utilização

Limitações
⚠️ Precisão moderada (67%) - alguns falsos positivos

⚠️ Dataset limitado - principalmente inglês

⚠️ Manipulações sofisticadas - desafio futuro

Aplicações Práticas
🔍 Verificação em redes sociais

📱 Extensão de navegador

🛡️ Ferramenta educacional

🔬 Análise de desinformação

🔮 MELHORIAS FUTURAS
Técnicas Avançadas
Ensemble learning com múltiplos modelos

Processamento em vídeo para memes animados

Análise de contexto com APIs de notícias

Detecção de deepfakes em memes

Expansão
Dataset em português

Mais técnicas de manipulação

API pública para desenvolvedores

Integração com plataformas

👥 CONTRIBUIÇÃO
Reportar Problemas
Issues no GitHub

Email: [seu-email]

Melhorar Projeto
Fork do repositório

Desenvolver feature

Testar extensivamente

Pull request

📄 LICENÇA
MIT License - Uso livre para fins educacionais e de pesquisa.

🎓 CONTEXTO ACADÊMICO
Disciplina: UNDB 4.0 Visão Computacional/PBL
Instituição: UNDB
Ano: 2025.2
Professor: Felipe Gomes

🌟 Projeto desenvolvido para combater desinformação através da Inteligência Artificial!