import numpy as np
import tensorflow as tf
from tensorflow import keras


class LightGCN(keras.layers.Layer):
    def __init__(self, adj_mat):
        """
        初始化LightGCN层
        :param adj_mat: 邻接矩阵
        """
        super().__init__()
        self.adj_mat = adj_mat

    def call(self, inputs, training=None, mask=None):
        """在图上进行一次卷积，即用输入的特征矩阵inputs和邻接矩阵相乘。"""
        output = tf.sparse.sparse_dense_matmul(self.adj_mat, inputs)
        return output


class Counterfactual(keras.layers.Layer):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.dim = dim

    def build(self, input_shape):
        self.Wk_u = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wk_u'
        )
        self.Wv_u = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wv_u'
        )
        self.Wq_pos_i = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wq_pos_i'
        )
        self.Wk_pos_i = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wk_pos_i'
        )
        self.Wv_pos_i = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wv_pos_i'
        )
        self.Wq_neg_i = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wq_neg_i'
        )
        self.Wk_neg_i = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wk_neg_i'
        )
        self.Wv_neg_i = self.add_weight(
            shape=[1, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            regularizer=keras.regularizers.l2(),
            name='Wv_neg_i'
        )
        self.linear_1 = keras.layers.Dense(units=4 * self.dim, activation='relu', use_bias=True)
        self.linear_2 = keras.layers.Dense(units=self.dim, activation='relu', use_bias=True)
        self.linear_3 = keras.layers.Dense(units=4 * self.dim, activation='relu', use_bias=True)
        self.linear_4 = keras.layers.Dense(units=self.dim, activation='relu', use_bias=True)
        self.linear_5 = keras.layers.Dense(units=4 * self.dim, activation='relu', use_bias=True)
        self.linear_6 = keras.layers.Dense(units=self.dim, activation='relu', use_bias=True)
        self.normalization = keras.layers.LayerNormalization(axis=1, epsilon=1e-6)  # 归一化

    def call(self, inputs, training=None, mask=None):
        # 输入
        E, user_batch, pos_item_batch, neg_item_batch = inputs
        E_u = E[:self.n_users]
        E_i = E[self.n_users:]
        X_u = tf.nn.embedding_lookup(E_u, user_batch)
        X_pos_i = tf.nn.embedding_lookup(E_i, pos_item_batch)
        X_neg_i = tf.nn.embedding_lookup(E_i, neg_item_batch)

        # 构造 Qi，Qi*，Ku，Vu，对应元素相乘
        K_u = tf.multiply(X_u, self.Wk_u)
        V_u = tf.multiply(X_u, self.Wv_u)

        Q_pos_i = tf.multiply(X_pos_i, self.Wq_pos_i)
        K_pos_i = tf.multiply(X_pos_i, self.Wk_pos_i)
        V_pos_i = tf.multiply(X_pos_i, self.Wv_pos_i)

        Q_neg_i = tf.multiply(X_neg_i, self.Wq_neg_i)
        K_neg_i = tf.multiply(X_neg_i, self.Wk_neg_i)
        V_neg_i = tf.multiply(X_neg_i, self.Wv_neg_i)

        # 升维
        K_u = K_u[:, None, :]
        V_u = V_u[:, :, None]

        Q_pos_i = Q_pos_i[:, :, None]
        K_pos_i = K_pos_i[:, None, :]
        V_pos_i = V_pos_i[:, :, None]

        Q_neg_i = Q_neg_i[:, :, None]
        K_neg_i = K_neg_i[:, None, :]
        V_neg_i = V_neg_i[:, :, None]

        # 用户偏好补全
        diff = tf.matmul(Q_pos_i - Q_neg_i, K_u)
        diff = tf.nn.softmax(diff / np.sqrt(self.dim), axis=-1)
        A_u = tf.matmul(diff, V_u)
        A_u = tf.squeeze(A_u, axis=-1)  # 降维
        X_u = X_u + A_u

        # 物品特征对齐
        A_pos_i = tf.matmul(Q_pos_i, K_pos_i)
        A_pos_i = tf.nn.softmax(A_pos_i / np.sqrt(self.dim), axis=-1)
        A_pos_i = tf.matmul(A_pos_i, V_pos_i)
        A_pos_i = tf.squeeze(A_pos_i, axis=-1)  # 降维
        X_pos_i = X_pos_i + A_pos_i

        A_neg_i = tf.matmul(Q_neg_i, K_neg_i)
        A_neg_i = tf.nn.softmax(A_neg_i / np.sqrt(self.dim), axis=-1)
        A_neg_i = tf.matmul(A_neg_i, V_neg_i)
        A_neg_i = tf.squeeze(A_neg_i, axis=-1)  # 降维
        X_neg_i = X_neg_i + A_neg_i

        # 线性层
        X_u_1 = self.linear_1(X_u)
        X_u_2 = self.linear_2(X_u_1)
        X_u_3 = X_u_2 + X_u
        X_u_3 = self.normalization(X_u_3)

        X_pos_i_1 = self.linear_3(X_pos_i)
        X_pos_i_2 = self.linear_4(X_pos_i_1)
        X_pos_i_3 = X_pos_i_2 + X_pos_i
        X_pos_i_3 = self.normalization(X_pos_i_3)

        X_neg_i_1 = self.linear_5(X_neg_i)
        X_neg_i_2 = self.linear_6(X_neg_i_1)
        X_neg_i_3 = X_neg_i_2 + X_neg_i
        X_neg_i_3 = self.normalization(X_neg_i_3)

        # 返回补全偏好后的用户表示，以及维度对齐后的项目表示
        E_u = tf.tensor_scatter_nd_update(
            E_u,
            indices=tf.expand_dims(user_batch, axis=1),
            updates=X_u_3
        )
        E_i = tf.tensor_scatter_nd_update(
            E_i,
            indices=tf.expand_dims(pos_item_batch, axis=1),
            updates=X_pos_i_3
        )
        E_i = tf.tensor_scatter_nd_update(
            E_i,
            indices=tf.expand_dims(neg_item_batch, axis=1),
            updates=X_neg_i_3
        )

        return tf.concat([E_u, E_i], axis=0)


if __name__ == '__main__':
    pass
