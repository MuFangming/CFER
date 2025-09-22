import tensorflow as tf
import numpy as np
import random as rd
import scipy.sparse as sp


class Data(tf.keras.utils.Sequence):
    def __init__(self, path, batch_size):
        """
        初始化函数。
        :param path: 数据集文件路径，目录下至少包含 train.txt，test.txt，i2e_all.txt，item2imgfeat.txt，itemtitle2vec.txt。
        :param batch_size: 批大小。
        """

        # 若数据集是 Taobao，为兼容性关闭标题特征（部分数据缺失）
        title_enable = True
        if 'Taobao' in path or 'taobao' in path:
            title_enable = False

        # 初始化
        self.batch_size = batch_size

        self.train_file = path + '/train.txt'  # 用户-物品 交互数据-训练集
        self.test_file = path + '/test.txt'  # 用户-物品 交互数据-测试集
        self.all_file = path + '/i2e_all.txt'  # 物品-实体 交互数据（汇总）

        self.img_feat_file = path + '/item2imgfeat.txt'  # 特征文件-图像特征
        self.text_feat_file = path + '/itemtitle2vec.txt'  # 特征文件-文本特征

        self.n_users = 0  # 用户数
        self.n_items = 0  # 物品数
        self.n_entity = 0  # 实体数

        self.n_R_in_train = 0  # 训练集中的用户-物品交互对的数量。
        self.n_R_in_test = 0  # 测试集中的用户-物品交互对的数量。

        self.neg_pools = {}  # 初始化负采样池（负样本用于BPR训练）

        # 统计用户数量、物品数量、实体数量
        self.user_id = set()  # 用户id集合，用于统计用户数量
        self.item_id = set()  # 物品id集合，用于统计商品数量
        self.entity_id = set()  # 实体id集合，用于统计商品数量
        with open(self.train_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    user_id_l = int(l[0])
                    items_id_l = [int(i) for i in l[1:]]
                    self.user_id.add(user_id_l)
                    self.item_id.update(items_id_l)
                    self.n_R_in_train += len(items_id_l)
        with open(self.test_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    user_id_l = int(l[0])
                    items_id_l = [int(i) for i in l[1:]]
                    self.user_id.add(user_id_l)
                    self.item_id.update(items_id_l)
                    self.n_R_in_test += len(items_id_l)
        with open(self.all_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    entity_id_l = [int(i) for i in l[1:]]
                    self.entity_id.update(entity_id_l)

        self.n_users = len(self.user_id)  # 用户节点数量
        self.n_items = len(self.item_id)  # 物品节点数量
        self.n_entity = len(self.entity_id)  # 实体节点数量

        ######################
        # 释放集合内存
        self.user_id.clear()
        self.item_id.clear()
        self.entity_id.clear()
        ######################

        # 构建训练集和测试集中：用户-物品 交互字典
        self.train_items_of_user = dict()  # 训练集中，train_items_of_user[x] 为用户 x 交互过的所有物品id
        self.test_items_of_user = dict()  # 测试集中，test_items_of_user[x] 为用户 x 交互过的所有物品id
        with open(self.train_file) as f_train:
            with open(self.test_file) as f_test:
                for l in f_train.readlines():
                    if len(l) > 0:
                        l = l.strip('\n').split(' ')
                        user_id_l = int(l[0])
                        items_id_l = [int(i) for i in l[1:]]
                        self.train_items_of_user[user_id_l] = items_id_l
                for l in f_test.readlines():
                    if len(l) > 0:
                        l = l.strip('\n').split(' ')
                        user_id_l = int(l[0])
                        items_id_l = [int(i) for i in l[1:]]
                        self.test_items_of_user[user_id_l] = items_id_l

        # 构建图中的：物品-实体 连接字典
        self.entities_of_item = dict()  # entities_of_item[x] 为物品 x 连接的所有实体 id
        with open(self.all_file) as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip('\n').split(' ')
                    item_id_l = int(l[0])
                    entities_id_l = [int(i) for i in l[1:]]
                    self.entities_of_item[item_id_l] = entities_id_l

        # 构建图中的：物品-图像特征 字典
        self.img_features_of_item = dict()  # img_features_of_item[x] 为物品 x 的图像特征
        with open(self.img_feat_file, 'r') as f:
            for l in f.readlines():
                if len(l) > 0:
                    l = l.strip().split(' ')
                    item_id_l = int(l[0])
                    feature = list(map(float, l[1:]))
                    self.img_features_of_item[item_id_l] = feature

        # 构建图中的：物品-文本特征 字典
        if title_enable:
            self.text_features_of_item = dict()  # text_features_of_item[x] 为物品 x 的文本特征
            with open(self.text_feat_file, 'r') as f:
                for l in f.readlines():
                    l = l.strip().split(' ')
                    item_id_l = int(l[0])
                    feature = list(map(float, l[1:]))
                    self.text_features_of_item[item_id_l] = feature

        # 图像以及文本的特征嵌入
        image_features = np.zeros((self.n_items, 4096), dtype=np.float32)
        for item_id, feature in self.img_features_of_item.items():
            image_features[item_id] = feature
        self.imageFeaMatrix = tf.constant(image_features, dtype=tf.float32)

        text_features = np.zeros((self.n_items, 300), dtype=np.float32)
        if title_enable:
            for item_id, feature in self.text_features_of_item.items():
                text_features[item_id] = feature
        self.textFeatMatrix = tf.constant(text_features, dtype=tf.float32)

    def get_adj_mat(self, a: float = 0.0):
        """
        获得归一化的邻接矩阵
        :param a: 是一个用于调节模型对流行度特征敏感度的系数。
        :return: Gui 的（归一化）邻接矩阵和 Guie 的（归一化）邻接矩阵
        """
        # 构建 用户-物品 交互矩阵 R_ui
        R_ui = sp.dok_matrix((self.n_users, self.n_items), dtype=np.float32)
        for user_id in self.train_items_of_user.keys():
            for item_id in self.train_items_of_user[user_id]:
                R_ui[user_id, item_id] = 1.0
        R_ui = R_ui.tolil()

        # 构建 物品-实体 交互矩阵 R_ie
        R_ie = sp.dok_matrix((self.n_items, self.n_entity), dtype=np.float32)
        for item_id in self.entities_of_item.keys():
            for entity_id in self.entities_of_item[item_id]:
                R_ie[item_id, entity_id] = 1.0
        R_ie = R_ie.tolil()

        # 创建 Gui 的邻接矩阵 adj_mat
        n_Gui = self.n_users + self.n_items
        adj_mat = sp.lil_matrix((n_Gui, n_Gui), dtype=np.float32)
        adj_mat[:self.n_users, self.n_users:] = R_ui
        adj_mat[self.n_users:, :self.n_users] = R_ui.T
        adj_mat = adj_mat.todok()

        # 创建 Guie 的邻接矩阵 adj_mat_all
        n_Guie = self.n_users + self.n_items + self.n_entity
        adj_mat_all = sp.lil_matrix((n_Guie, n_Guie), dtype=np.float32)
        adj_mat_all[:self.n_users, self.n_users: self.n_users + self.n_items] = R_ui
        adj_mat_all[self.n_users: self.n_users + self.n_items, :self.n_users] = R_ui.T
        adj_mat_all[self.n_users: self.n_users + self.n_items, self.n_users + self.n_items:] = R_ie
        adj_mat_all[self.n_users + self.n_items:, self.n_users: self.n_users + self.n_items] = R_ie.T

        # 对邻接矩阵 adj_mat 进行归一化（拉普拉斯矩阵变体，D^(-1/2)AD^(-1/2-a)）
        d = np.array(adj_mat.sum(axis=1)).flatten()  # 度列表。sum(axis=1)表示对行进行求和。
        d_inv_lef = np.where(d == 0.0, 0.0, d ** (-0.5))
        d_inv_rig = np.where(d == 0.0, 0.0, d ** (-0.5 - a))
        d_mat_inv_lef = sp.diags(d_inv_lef, format='csr')  # 度矩阵 D 的 -1/2 次方。采用稀疏矩阵‘csr’格式。
        d_mat_inv_rig = sp.diags(d_inv_rig, format='csr')  # 度矩阵 D 的 -1/2-a 次方。采用稀疏矩阵‘csr’格式。
        norm_adj_mat = adj_mat + sp.eye(adj_mat.shape[0], dtype=np.float32)
        norm_adj_mat = (d_mat_inv_lef.dot(norm_adj_mat)).dot(d_mat_inv_rig)  # 归一化的邻接矩阵（拉普拉斯矩阵变体）。

        # 对邻接矩阵 adj_mat_all 进行归一化（拉普拉斯矩阵变体，D^(-1/2)AD^(-1/2-a)）
        d = np.array(adj_mat_all.sum(axis=1)).flatten()  # 度列表。sum(axis=1)表示对行进行求和。
        d_inv_lef = np.where(d == 0.0, 0.0, d ** (-0.5))
        d_inv_rig = np.where(d == 0.0, 0.0, d ** (-0.5 - a))
        d_mat_inv_lef = sp.diags(d_inv_lef, format='csr')  # 度矩阵 D 的 -1/2 次方。采用稀疏矩阵‘csr’格式。
        d_mat_inv_rig = sp.diags(d_inv_rig, format='csr')  # 度矩阵 D 的 -1/2-a 次方。采用稀疏矩阵‘csr’格式。
        norm_adj_mat_all = adj_mat_all + sp.eye(adj_mat_all.shape[0], dtype=np.float32)
        norm_adj_mat_all = (d_mat_inv_lef.dot(norm_adj_mat_all)).dot(d_mat_inv_rig)  # 归一化的邻接矩阵（拉普拉斯矩阵变体）。

        # 将 norm_adj_mat 转换为 tf.sparse.SparseTensor 类型的稀疏矩阵
        coo = norm_adj_mat.tocoo()
        indices = np.vstack([coo.row, coo.col]).transpose()
        norm_adj_mat = tf.sparse.SparseTensor(
            indices=indices,
            values=coo.data,
            dense_shape=coo.shape
        )
        norm_adj_mat = tf.sparse.reorder(norm_adj_mat)

        # 将 norm_adj_mat_all 转换为 tf.sparse.SparseTensor 类型的稀疏矩阵
        coo = norm_adj_mat_all.tocoo()
        indices = np.vstack([coo.row, coo.col]).transpose()
        norm_adj_mat_all = tf.sparse.SparseTensor(
            indices=indices,
            values=coo.data,
            dense_shape=coo.shape
        )
        norm_adj_mat_all = tf.sparse.reorder(norm_adj_mat_all)

        # 返回归一化的邻接矩阵
        return norm_adj_mat, norm_adj_mat_all

    def __getitem__(self, index):
        """
        数据 batch 采样，用于训练模型
        :param index: 由于batch是随机采样的，因此 index 不起作用
        :return: 返回一批 (user, pos_item, neg_item) 三元组
        """

        # 从‘训练集’中随机抽取一批用户，并抽取该用户的正、负物品样本。
        user_batch = rd.sample(self.train_items_of_user.keys(), self.batch_size)  # 用户批
        pos_item_batch = []  # 正样本批
        neg_item_batch = []  # 负样本批
        for u in user_batch:
            pos_item = rd.choice(self.train_items_of_user[u])  # 从用户 u 的交互样本中随机挑选一个，作正样本。
            pos_item_batch.append(pos_item)
            while True:
                random_item = rd.choice(range(self.n_items))  # 随机选取一个物品id
                if random_item not in self.train_items_of_user[u]:  # 若选取的物品与用户u无交互，则作负样本
                    neg_item_batch.append(random_item)
                    break
        user_batch = np.asarray(user_batch)
        pos_item_batch = np.asarray(pos_item_batch)
        neg_item_batch = np.asarray(neg_item_batch)

        # 从‘训练集’中随机抽取一批物品，并抽取该物品的正、负实体样本。
        item_batch = rd.sample(self.entities_of_item.keys(), self.batch_size)  # 物品批
        pos_entity_batch = []  # 正样本批
        neg_entity_batch = []  # 负样本批
        for i in item_batch:
            pos_entity = rd.choice(self.entities_of_item[i])  # 从用户 u 的交互样本中随机挑选一个，作正样本。
            pos_entity_batch.append(pos_entity)
            while True:
                random_entity = rd.choice(range(self.n_entity))  # 随机选取一个物品id
                if random_entity not in self.entities_of_item[i]:  # 若选取的物品与用户u无交互，则作负样本
                    neg_entity_batch.append(random_entity)
                    break
        item_batch = np.asarray(item_batch)
        pos_entity_batch = np.asarray(pos_entity_batch)
        neg_entity_batch = np.asarray(neg_entity_batch)

        # 返回‘训练集’的采样结果
        return user_batch, pos_item_batch, neg_item_batch, item_batch, pos_entity_batch, neg_entity_batch

    def __len__(self):
        """返回‘训练集’长度，即采样次数。"""
        return self.n_R_in_train // self.batch_size + 1

    def print_statistics(self):
        """打印数据集信息。"""
        print(f'用户数量：{self.n_users}，物品数量：{self.n_items}，语义实体数量：{self.n_entity}。')
        print(f'训练集中，用户-物品交互数量：{self.n_R_in_train}，测试集中，用户-物品交互数量：{self.n_R_in_test}。', end='')
        print(f'用户-物品总交互数量：{self.n_R_in_train + self.n_R_in_test}。')
        print(f'总交互矩阵密度：{(self.n_R_in_train + self.n_R_in_test) / (self.n_users * self.n_items)}。')
        print(f'数据集长度：{self.__len__()}')


if __name__ == '__main__':
    data = Data(path='Data/Art', batch_size=8)
    data.print_statistics()
