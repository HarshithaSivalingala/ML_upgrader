"""
RAG Service with semantic embeddings.
Finds relevant migration examples for better LLM prompts.
"""
import json
import hashlib
import numpy as np
import os
from pathlib import Path
from typing import List, Dict, Optional
import openai


class RAGService:
    """
    Retrieval-Augmented Generation for code migration.
    
    Uses semantic embeddings to find similar code patterns.
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        
        # Storage
        storage_path = self.config.get('rag_storage', '.ml-upgrader/rag')
        self.storage = Path(storage_path)
        self.storage.mkdir(parents=True, exist_ok=True)
        
        # Embedding provider
        self.provider = self.config.get('embedding_provider', 'openai')
        
        if self.provider == 'openai':
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                print("⚠️ Warning: OPENAI_API_KEY not found. RAG disabled.")
                self.provider = None
            else:
                self.client = openai.OpenAI(api_key=api_key)
                self.model = 'text-embedding-3-small'  # Cheap: $0.02/1M tokens
        
        # Load data
        self.examples = self._load_examples()
        self.embeddings = self._load_embeddings()
        
        # Build index if needed
        if self.provider and len(self.embeddings) != len(self.examples):
            self._build_embeddings()
    
    def retrieve_examples(
        self, 
        code: str, 
        framework: str, 
        top_k: int = 3
    ) -> List[Dict]:
        """
        Find semantically similar examples.
        
        Args:
            code: Code to find examples for
            framework: Filter by framework
            top_k: Number of examples to return
            
        Returns:
            List of similar examples with similarity scores
        """
        if not self.provider:
            # Fallback: return all framework examples
            return [ex for ex in self.examples if ex['framework'] == framework][:top_k]
        
        # Filter by framework
        fw_examples = [
            (i, ex) for i, ex in enumerate(self.examples) 
            if ex['framework'] == framework
        ]
        
        if not fw_examples:
            return []
        
        # Get indices and embeddings
        indices = [i for i, _ in fw_examples]
        fw_embeddings = np.array([self.embeddings[i] for i in indices])
        
        # Embed query code
        code_embedding = self._embed(code)
        if code_embedding is None:
            return [ex for _, ex in fw_examples][:top_k]
        
        # Calculate similarity
        similarities = self._cosine_similarity(code_embedding, fw_embeddings)
        
        # Get top-k
        top_idx = np.argsort(similarities)[-top_k:][::-1]
        
        # Build results
        results = []
        for idx in top_idx:
            if similarities[idx] > 0.3:  # Similarity threshold
                orig_idx = indices[idx]
                results.append({
                    **self.examples[orig_idx],
                    'similarity': float(similarities[idx])
                })
        
        return results if results else [ex for _, ex in fw_examples][:top_k]
    
    def add_example(
        self, 
        before: str, 
        after: str, 
        pattern: str,
        framework: str,
        description: str = None
    ):
        """
        Add a new example from successful migration.
        Learns over time!
        """
        # Generate ID
        ex_id = hashlib.sha256(before.encode()).hexdigest()[:12]
        example_id = f"{framework}_{pattern}_{ex_id}"
        
        # Check duplicate
        if any(ex['id'] == example_id for ex in self.examples):
            return
        
        # Create example
        example = {
            'id': example_id,
            'before': before,
            'after': after,
            'pattern': pattern,
            'framework': framework,
            'description': description or f"{framework} - {pattern}"
        }
        
        # Add to examples
        self.examples.append(example)
        
        # Generate embedding
        if self.provider:
            embedding = self._embed(before)
            if embedding is not None:
                self.embeddings.append(embedding)
        
        # Save
        self._save_examples()
        if self.provider:
            self._save_embeddings()
        
        print(f"📚 Learned new pattern: {pattern}")
    
    def _embed(self, text: str) -> Optional[np.ndarray]:
        """Generate embedding for text."""
        if not self.provider:
            return None
        
        try:
            if self.provider == 'openai':
                response = self.client.embeddings.create(
                    model=self.model,
                    input=text
                )
                return np.array(response.data[0].embedding)
        except Exception as e:
            print(f"⚠️ Embedding failed: {e}")
            return None
    
    def _cosine_similarity(
        self, 
        vec1: np.ndarray, 
        vec2: np.ndarray
    ) -> np.ndarray:
        """Calculate cosine similarity."""
        # Normalize
        vec1_norm = vec1 / np.linalg.norm(vec1)
        vec2_norm = vec2 / np.linalg.norm(vec2, axis=1, keepdims=True)
        
        # Dot product
        return np.dot(vec2_norm, vec1_norm)
    
    def _build_embeddings(self):
        """Build embeddings for all examples."""
        print(f"🔄 Building embeddings for {len(self.examples)} examples...")
        
        self.embeddings = []
        for ex in self.examples:
            embedding = self._embed(ex['before'])
            if embedding is not None:
                self.embeddings.append(embedding)
        
        self._save_embeddings()
        print(f"✅ Embeddings built")
    
    def _load_examples(self) -> List[Dict]:
        """Load examples from disk or use built-in."""
        file = self.storage / 'examples.json'
        
        if file.exists():
            with open(file) as f:
                return json.load(f)
        
        # Built-in starter examples
        return [
            {
                'id': 'tf_session_001',
                'before': '''with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    for epoch in range(100):
        _, loss = sess.run([train_op, loss_op], feed_dict={x: batch_x, y: batch_y})
        print(f"Loss: {loss}")''',
                'after': '''# Eager execution - no session needed
for epoch in range(100):
    with tf.GradientTape() as tape:
        loss = loss_fn(model(batch_x), batch_y)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    print(f"Loss: {loss}")''',
                'pattern': 'session_removal',
                'framework': 'tensorflow',
                'description': 'Remove Session and convert to eager execution with GradientTape'
            },
            {
                'id': 'tf_placeholder_001',
                'before': '''x = tf.placeholder(tf.float32, [None, 784], name='input')
y = tf.placeholder(tf.float32, [None, 10], name='labels')

logits = model(x)
loss = tf.nn.softmax_cross_entropy_with_logits(labels=y, logits=logits)''',
                'after': '''@tf.function
def train_step(x, y):
    # x and y are now function parameters
    with tf.GradientTape() as tape:
        logits = model(x)
        loss = tf.nn.softmax_cross_entropy_with_logits(labels=y, logits=logits)
    return loss''',
                'pattern': 'placeholder_to_param',
                'framework': 'tensorflow',
                'description': 'Convert placeholders to function parameters'
            },
            {
                'id': 'tf_get_variable_001',
                'before': '''W = tf.get_variable('weights', shape=[784, 10], 
                         initializer=tf.glorot_uniform_initializer())
b = tf.get_variable('bias', shape=[10], initializer=tf.zeros_initializer())''',
                'after': '''W = tf.Variable(
    tf.keras.initializers.GlorotUniform()([784, 10]), 
    name='weights'
)
b = tf.Variable(tf.zeros([10]), name='bias')''',
                'pattern': 'get_variable_to_variable',
                'framework': 'tensorflow',
                'description': 'Convert tf.get_variable to tf.Variable with proper initializers'
            },
            {
                'id': 'tf_slim_dataset_001',
                'before': '''from datasets import flowers
import tensorflow.contrib.slim as slim

dataset = flowers.get_split('train', FLAGS.dataset_dir)
provider = slim.dataset_data_provider.DatasetDataProvider(
    dataset,
    common_queue_capacity=2 * FLAGS.batch_size,
    common_queue_min=FLAGS.batch_size
)
images, labels = provider.get(['image', 'label'])''',
                'after': '''import os
import tensorflow as tf

# Get file paths
file_pattern = os.path.join(FLAGS.dataset_dir, 'flowers_train_*.tfrecord')
filenames = tf.io.gfile.glob(file_pattern)

# Create dataset
dataset = tf.data.TFRecordDataset(filenames)

def parse_fn(example):
    features = {
        'image/encoded': tf.io.FixedLenFeature([], tf.string),
        'image/class/label': tf.io.FixedLenFeature([], tf.int64),
    }
    parsed = tf.io.parse_single_example(example, features)
    image = tf.io.decode_image(parsed['image/encoded'], channels=3)
    label = parsed['image/class/label']
    return image, label

# Map and batch
dataset = dataset.map(parse_fn, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.batch(FLAGS.batch_size)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# Iterate
for images, labels in dataset:
    # Training loop
    pass''',
                'pattern': 'slim_to_tfdata',
                'framework': 'tensorflow',
                'description': 'Convert slim dataset loading to tf.data.Dataset pipeline'
            },
            {
                'id': 'tf_optimizer_001',
                'before': '''optimizer = tf.train.GradientDescentOptimizer(learning_rate=0.01)
train_op = optimizer.minimize(loss)

with tf.Session() as sess:
    sess.run(train_op)''',
                'after': '''optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)

# In training loop:
with tf.GradientTape() as tape:
    loss = compute_loss()
    
gradients = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(gradients, model.trainable_variables))''',
                'pattern': 'optimizer_update',
                'framework': 'tensorflow',
                'description': 'Update optimizer to TF2 style with GradientTape'
            },
        ]
    
    def _save_examples(self):
        """Save examples to disk."""
        with open(self.storage / 'examples.json', 'w') as f:
            json.dump(self.examples, f, indent=2)
    
    def _load_embeddings(self) -> List[np.ndarray]:
        """Load embeddings from disk."""
        file = self.storage / 'embeddings.npy'
        if file.exists():
            try:
                return list(np.load(file, allow_pickle=True))
            except:
                return []
        return []
    
    def _save_embeddings(self):
        """Save embeddings to disk."""
        if self.embeddings:
            np.save(
                self.storage / 'embeddings.npy', 
                np.array(self.embeddings, dtype=object)
            )