import tensorflow as tf
from tensorflow import keras
from layers import LightGCN, Counterfactual


class MyModel(keras.Model):
    """模型"""

    def __init__(self, n_users, n_items, n_entity, adj_mat, adj_mat_all, img_feature, text_feature):
        super().__init__()

        # 模型超参数
        self.n_users = n_users  # 用户数
        self.n_items = n_items  # 物品数
        self.n_entity = n_entity  # 实体数
        self.adj_mat = adj_mat  # 归一化后的邻接矩阵
        self.adj_mat_all = adj_mat_all  # 归一化后的邻接矩阵
        self.img_feature = tf.constant(img_feature, dtype=tf.float32)  # 图像特征，不可训练
        self.text_feature = tf.constant(text_feature, dtype=tf.float32)  # 文本特征，不可训练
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

        self.user_embedding_Gt = self.add_weight(

            shape=[self.n_users, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            dtype=tf.float32,
            trainable=True,
            name='user_embedding_Gt'
        )
        self.w_t = self.add_weight(
            name='w_t',
            shape=[300, self.dim],
            initializer=keras.initializers.GlorotUniform(),
            trainable=True,
            dtype=tf.float32
        )

        # 网络组件
        self.Gr_layer_1 = LightGCN(self.adj_mat)
        self.Gr_layer_2 = LightGCN(self.adj_mat)
        self.Gr_layer_3 = LightGCN(self.adj_mat)
        self.Gr_layer_4 = LightGCN(self.adj_mat)
        self.Gs_layer_1 = LightGCN(self.adj_mat_all)
        self.Gv_layer_1 = LightGCN(self.adj_mat)
        self.Gv_layer_2 = LightGCN(self.adj_mat)
        self.Gv_layer_3 = LightGCN(self.adj_mat)
        self.Gv_layer_4 = LightGCN(self.adj_mat)
        self.Gt_layer_1 = LightGCN(self.adj_mat)

        self.cf_layer_1 = Counterfactual(self.n_users, self.n_items, self.dim)
        self.cf_layer_2 = Counterfactual(self.n_users, self.n_items, self.dim)
        self.cf_layer_3 = Counterfactual(self.n_users, self.n_items, self.dim)
        self.cf_layer_4 = Counterfactual(self.n_users, self.n_items, self.dim)
        self.cf_layer_5 = Counterfactual(self.n_users, self.n_items, self.dim)
        self.cf_layer_6 = Counterfactual(self.n_users, self.n_items, self.dim)
        self.cf_layer_7 = Counterfactual(self.n_users, self.n_items, self.dim)
        self.cf_layer_8 = Counterfactual(self.n_users, self.n_items, self.dim)

    def call(self, inputs, training=None, mask=None):
        """前向传播"""

        # 输入
        user_batch, pos_item_batch, neg_item_batch = inputs

        # Gr 网络（4层）+反事实（2层）
        E0_Gr = tf.concat([self.user_embedding_Gr, self.item_embedding_Gr], axis=0)  # 按行连接
        E1_Gr = self.Gr_layer_1(E0_Gr)
        E2_Gr = self.Gr_layer_2(E1_Gr)
        E3_Gr = self.Gr_layer_3(E2_Gr)
        E4_Gr = self.Gr_layer_4(E3_Gr)
        E1_Gr_cf = self.cf_layer_1(inputs=(E4_Gr, user_batch, pos_item_batch, neg_item_batch))
        E2_Gr_cf = self.cf_layer_2(inputs=(E1_Gr_cf, user_batch, pos_item_batch, neg_item_batch))

        # Gs 网络（1层）+反事实（2层）
        E0_Gs = tf.concat([self.user_embedding_Gs, self.item_embedding_Gs, self.entity_embedding_Gs], axis=0)  # 按行连接
        E1_Gs = self.Gs_layer_1(E0_Gs)
        E1_Gs_cf = self.cf_layer_3(inputs=(E1_Gs[:self.n_users + self.n_items], user_batch, pos_item_batch, neg_item_batch))
        E2_Gs_cf = self.cf_layer_4(inputs=(E1_Gs_cf, user_batch, pos_item_batch, neg_item_batch))

        # Gv 网络（4层）+反事实（2层）
        v_embedding = tf.matmul(self.img_feature, self.w_v)
        E0_Gv = tf.concat([self.user_embedding_Gv, v_embedding], axis=0)  # 按行连接
        E1_Gv = self.Gv_layer_1(E0_Gv)
        E2_Gv = self.Gv_layer_2(E1_Gv)
        E3_Gv = self.Gv_layer_3(E2_Gv)
        E4_Gv = self.Gv_layer_4(E3_Gv)
        E1_Gv_cf = self.cf_layer_5(inputs=(E4_Gv, user_batch, pos_item_batch, neg_item_batch))
        E2_Gv_cf = self.cf_layer_6(inputs=(E1_Gv_cf, user_batch, pos_item_batch, neg_item_batch))

        # Gt 网络（1层）+反事实（2层）
        t_embedding = tf.matmul(self.text_feature, self.w_t)
        E0_Gt = tf.concat([self.user_embedding_Gt, t_embedding], axis=0)  # 按行连接
        E1_Gt = self.Gt_layer_1(E0_Gt)
        E1_Gt_cf = self.cf_layer_7(inputs=(E1_Gt, user_batch, pos_item_batch, neg_item_batch))
        E2_Gt_cf = self.cf_layer_8(inputs=(E1_Gt_cf, user_batch, pos_item_batch, neg_item_batch))

        return E4_Gr, E1_Gs, E4_Gv, E1_Gt, E2_Gr_cf, E2_Gs_cf, E2_Gv_cf, E2_Gt_cf
