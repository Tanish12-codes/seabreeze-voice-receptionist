FROM python:3.11-slim

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app
RUN chown user:user .
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860

# The CPU build of torch saves several GB over the default one.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Fetch the search model now, so the first guest doesn't wait for the download.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

COPY --chown=user . .
RUN python -c "from voice.local import LocalVoice; LocalVoice().load()"
EXPOSE 7860
CMD ["python", "app.py"]
