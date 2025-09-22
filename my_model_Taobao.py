import tensorflow as tf
from tensorflow import keras
from layers import LightGCN, Counterfactual


class MyModel(keras.Model):
    """模型"""

    def __init__(self, n_users, n_items, n_entity, adj_mat, adj_mat_all, img_feature):
        super().__init__()

        # 模型超参数
        self.n_users = n_users  # 用户数
        self.n_items = n_items  # 物品数
        self.n_entity = n_entity  # 实体数
        self.adj_mat = adj_mat  # 归一化后的邻接矩阵
        self.adj_mat_all = adj_mat_all  # 归一化后的邻接矩阵
        self.img_feature = tf.constant(img_feature, dtype=tf.float32)  # 图像特征，不可训练
        self.dim = 180  # 嵌入维度

        # 可训练参数
        self.user_embedding_Gr = self.add_weight(
            shape=[self.n_users, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='user_embedding_Gr'
        )
        self.item_embedding_Gr = self.add_weight(
            shape=[self.n_items, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='item_embedding_Gr'
        )

        self.user_embedding_Gs = self.add_weight(
            shape=[self.n_users, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='user_embedding_Gs'
        )
        self.item_embedding_Gs = self.add_weight(
            shape=[self.n_items, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='item_embedding_Gs'
        )
        self.entity_embedding_Gs = self.add_weight(
            shape=[self.n_entity, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='entity_embedding_Gs'
        )

        self.user_embedding_Gv = self.add_weight(
            shape=[self.n_users, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='user_embedding_Gv'
        )
        self.w_v = self.add_weight(
            shape=[4096, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='w_v'
        )

        # 网络组件
        self.lgcn_layer_1 = LightGCN(self.adj_mat)
        self.lgcn_layer_2 = LightGCN(self.adj_mat_all)
        self.cf_layer = Counterfactual(self.n_users, self.n_items, self.dim)

    def call(self, inputs, training=None, mask=None):
        """前向传播"""

        # 输入
        user_batch, pos_item_batch, neg_item_batch = inputs

        # Gr 网络（4层）+反事实（3层）
        E0_Gr = tf.concat([self.user_embedding_Gr, self.item_embedding_Gr], axis=0)  # 按行连接
        E1_Gr = self.lgcn_layer_1(E0_Gr)
        E2_Gr = self.lgcn_layer_1(E1_Gr)
        E3_Gr = self.lgcn_layer_1(E2_Gr)
        E4_Gr = self.lgcn_layer_1(E3_Gr)
        E1_Gr_cf = self.cf_layer(inputs=(E4_Gr, user_batch, pos_item_batch, neg_item_batch))
        E2_Gr_cf = self.cf_layer(inputs=(E1_Gr_cf, user_batch, pos_item_batch, neg_item_batch))
        E3_Gr_cf = self.cf_layer(inputs=(E2_Gr_cf, user_batch, pos_item_batch, neg_item_batch))

        # Gs 网络（1层）+反事实（3层）
        E0_Gs = tf.concat([self.user_embedding_Gs, self.item_embedding_Gs, self.entity_embedding_Gs], axis=0)  # 按行连接
        E1_Gs = self.lgcn_layer_2(E0_Gs)
        E1_Gs_cf = self.cf_layer(inputs=(E1_Gs[:self.n_users + self.n_items], user_batch, pos_item_batch, neg_item_batch))
        E2_Gs_cf = self.cf_layer(inputs=(E1_Gs_cf, user_batch, pos_item_batch, neg_item_batch))
        E3_Gs_cf = self.cf_layer(inputs=(E2_Gs_cf, user_batch, pos_item_batch, neg_item_batch))

        # Gv 网络（2层）+反事实（3层）
        v_embedding = tf.matmul(self.img_feature, self.w_v)
        E0_Gv = tf.concat([self.user_embedding_Gv, v_embedding], axis=0)  # 按行连接
        E1_Gv = self.lgcn_layer_1(E0_Gv)
        E2_Gv = self.lgcn_layer_1(E1_Gv)
        E1_Gv_cf = self.cf_layer(inputs=(E2_Gv, user_batch, pos_item_batch, neg_item_batch))
        E2_Gv_cf = self.cf_layer(inputs=(E1_Gv_cf, user_batch, pos_item_batch, neg_item_batch))
        E3_Gv_cf = self.cf_layer(inputs=(E2_Gv_cf, user_batch, pos_item_batch, neg_item_batch))

        return E4_Gr, E1_Gs, E2_Gv, None, E3_Gr_cf, E3_Gs_cf, E3_Gv_cf, None
