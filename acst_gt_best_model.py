import torch
import torch.nn as nn


class TimeStepSectionEmbedding(nn.Module):
    def __init__(self, in_dim=2, d_model=128):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)

    def forward(self, x):
        return self.proj(x)


class NodeSpecificControlFiLM(nn.Module):
    def __init__(self, control_dim=16, static_dim=8, d_model=128):
        super().__init__()
        self.film_mlp = nn.Sequential(
            nn.Linear(control_dim + static_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

    def forward(self, h, control_g, static_r):
        batch_size, seq_len, num_nodes, _ = h.shape
        control_expanded = control_g.unsqueeze(2).expand(batch_size, seq_len, num_nodes, -1)
        static_expanded = static_r.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, num_nodes, -1)
        film_input = torch.cat([control_expanded, static_expanded], dim=-1)
        film_params = self.film_mlp(film_input)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        return (1.0 + gamma) * h + beta


class HydraulicTimeStepGraphConv(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        self.message_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h_tilde, x_raw, edge_index, edge_dist):
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f"edge_index shape must be (2, E), got {tuple(edge_index.shape)}")
        if edge_dist.dim() != 1 or edge_dist.size(0) != edge_index.size(1):
            raise ValueError(
                f"edge_dist shape must be (E,) and aligned with edge_index, got {tuple(edge_dist.shape)}"
            )

        src = edge_index[0].long()
        dst = edge_index[1].long()

        water_level = x_raw[..., 0]
        flow_velocity = x_raw[..., 1]

        v_i = flow_velocity[:, :, src]
        v_j = flow_velocity[:, :, dst]
        delta_h = water_level[:, :, src] - water_level[:, :, dst]
        d_ij = edge_dist.view(1, 1, -1).expand_as(v_i)

        edge_features = torch.stack([v_i, v_j, delta_h, d_ij], dim=-1)
        alpha = self.edge_mlp(edge_features).squeeze(-1)

        h_src = self.message_proj(h_tilde[:, :, src, :])
        messages = h_src * alpha.unsqueeze(-1)

        aggregated = torch.zeros_like(h_tilde)
        dst_index = dst.view(1, 1, -1, 1).expand_as(messages)
        aggregated.scatter_add_(dim=2, index=dst_index, src=messages)
        return self.norm(h_tilde + aggregated)


class ACSTGTBestModel(nn.Module):
    """
    Fixed best ACST-GT variant:
    - Historical Gate FiLM with residual_identity mode
    - HydraulicTimeStepGraphConv
    - Graph-first flatten Transformer
    - Simple additive future decoder
    """

    def __init__(
        self,
        num_nodes=210,
        x_dim=2,
        control_dim=16,
        static_dim=8,
        boundary_dim=2,
        seq_len=288,
        pred_len=288,
        d_model=128,
        n_heads=4,
        e_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        future_encoder_layers=1,
        hist_gate_film_alpha_init=0.05,
        hist_gate_film_alpha_max=1.0,
        print_shape_check=True,
    ):
        super().__init__()
        self.model_type = "acst_gt_best"
        self.model_name = "acst_gt_best"
        self.model_variant = "acst_gt_best"

        self.num_nodes = int(num_nodes)
        self.x_dim = int(x_dim)
        self.control_dim = int(control_dim)
        self.static_dim = int(static_dim)
        self.boundary_dim = int(boundary_dim)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.e_layers = int(e_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.future_encoder_layers = int(future_encoder_layers)
        self.hist_gate_film_alpha_init = float(hist_gate_film_alpha_init)
        self.hist_gate_film_alpha_max = float(hist_gate_film_alpha_max)
        self.print_shape_check = bool(print_shape_check)

        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if not (0.0 < self.hist_gate_film_alpha_init < self.hist_gate_film_alpha_max):
            raise ValueError("hist_gate_film_alpha_init must satisfy 0 < init < hist_gate_film_alpha_max")

        self.input_embed = TimeStepSectionEmbedding(in_dim=self.x_dim, d_model=self.d_model)
        self.control_film = NodeSpecificControlFiLM(
            control_dim=self.control_dim,
            static_dim=self.static_dim,
            d_model=self.d_model,
        )
        self.graph_conv = HydraulicTimeStepGraphConv(d_model=self.d_model)

        raw_init = torch.log(
            torch.tensor(
                self.hist_gate_film_alpha_init
                / (self.hist_gate_film_alpha_max - self.hist_gate_film_alpha_init),
                dtype=torch.float32,
            )
        )
        self.hist_gate_film_alpha_raw = nn.Parameter(
            torch.full((1, 1, 1, self.d_model), float(raw_init.item()))
        )

        self.hist_token_input_dim = self.num_nodes * self.d_model + self.control_dim + self.boundary_dim
        self.flatten_proj = nn.Sequential(
            nn.Linear(self.hist_token_input_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.d_model),
        )

        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, self.d_model))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            batch_first=True,
            norm_first=False,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.e_layers)

        self.global_context_proj = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.d_model),
        )
        self.local_context_proj = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.d_model),
        )

        self.node_emb = nn.Parameter(torch.zeros(1, self.num_nodes, self.d_model))
        nn.init.trunc_normal_(self.node_emb, std=0.02)
        self.node_norm = nn.LayerNorm(self.d_model)

        self.simple_future_encoder = nn.GRU(
            input_size=self.control_dim + self.boundary_dim,
            hidden_size=self.d_model,
            num_layers=self.future_encoder_layers,
            batch_first=True,
            dropout=self.dropout if self.future_encoder_layers > 1 else 0.0,
        )
        self.simple_static_proj = nn.Sequential(
            nn.Linear(self.static_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.d_model),
        )
        self.simple_decoder_norm = nn.LayerNorm(self.d_model)
        self.simple_output_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, 1),
        )

        self._printed_shapes = False

    def forward(
        self,
        x_hist,
        gate_hist,
        wusong_hist,
        gate_fut,
        wusong_fut,
        static_r,
        y_last=None,
        edge_index=None,
        edge_dist=None,
        return_intermediates=False,
    ):
        del y_last

        if edge_index is None or edge_dist is None:
            raise ValueError("ACSTGTBestModel requires edge_index and edge_dist.")

        batch_size, seq_len, num_nodes, x_dim = x_hist.shape
        if seq_len != self.seq_len or num_nodes != self.num_nodes or x_dim != self.x_dim:
            raise ValueError(
                f"x_hist shape mismatch: got {tuple(x_hist.shape)}, "
                f"expected [B, {self.seq_len}, {self.num_nodes}, {self.x_dim}]"
            )

        h0 = self.input_embed(x_hist)
        h_film = self.control_film(h0, gate_hist, static_r)
        hist_gate_alpha = self.hist_gate_film_alpha_max * torch.sigmoid(self.hist_gate_film_alpha_raw)
        h_tilde = h0 + hist_gate_alpha * (h_film - h0)

        h_graph = self.graph_conv(h_tilde, x_hist, edge_index, edge_dist)
        h_graph_flat = h_graph.reshape(batch_size, seq_len, num_nodes * self.d_model)

        hist_token_input = torch.cat([h_graph_flat, gate_hist, wusong_hist], dim=-1)
        hist_tokens = self.flatten_proj(hist_token_input)
        hist_tokens = hist_tokens + self.temporal_pos_embed
        hist_encoded = self.temporal_encoder(hist_tokens)

        hist_last = hist_encoded[:, -1, :]
        hist_mean = hist_encoded.mean(dim=1)
        global_context = self.global_context_proj(torch.cat([hist_last, hist_mean], dim=-1))

        graph_last = h_graph[:, -1, :, :]
        graph_mean = h_graph.mean(dim=1)
        local_context = self.local_context_proj(torch.cat([graph_last, graph_mean], dim=-1))

        history_context = self.node_norm(global_context[:, None, :] + local_context + self.node_emb)

        future_exog = torch.cat([gate_fut, wusong_fut], dim=-1)
        u_future, _ = self.simple_future_encoder(future_exog)
        static_emb = self.simple_static_proj(static_r)
        s_future = history_context[:, None, :, :] + u_future[:, :, None, :] + static_emb[None, None, :, :]
        s_future = self.simple_decoder_norm(s_future)
        head_out = self.simple_output_head(s_future).squeeze(-1)
        y_hat = head_out

        if self.print_shape_check and not self._printed_shapes:
            print("ACSTGTBestModel shape check:")
            print(f"  X_hist:          {tuple(x_hist.shape)}")
            print(f"  Gate_hist:       {tuple(gate_hist.shape)}")
            print(f"  W_hist:          {tuple(wusong_hist.shape)}")
            print(f"  Gate_fut:        {tuple(gate_fut.shape)}")
            print(f"  W_fut:           {tuple(wusong_fut.shape)}")
            print(f"  Static_R:        {tuple(static_r.shape)}")
            print(f"  Edge_index:      {tuple(edge_index.shape)}")
            print(f"  Edge_dist:       {tuple(edge_dist.shape)}")
            print(f"  H0:              {tuple(h0.shape)}")
            print(f"  H_film:          {tuple(h_film.shape)}")
            print(f"  H_tilde:         {tuple(h_tilde.shape)}")
            print(f"  H_graph:         {tuple(h_graph.shape)}")
            print(f"  H_graph_flat:    {tuple(h_graph_flat.shape)}")
            print(f"  Hist_token_in:   {tuple(hist_token_input.shape)}")
            print(f"  Hist_tokens:     {tuple(hist_tokens.shape)}")
            print(f"  Hist_encoded:    {tuple(hist_encoded.shape)}")
            print(f"  Global_context:  {tuple(global_context.shape)}")
            print(f"  Local_context:   {tuple(local_context.shape)}")
            print(f"  History_context: {tuple(history_context.shape)}")
            print(f"  Future_exog:     {tuple(future_exog.shape)}")
            print(f"  U_future:        {tuple(u_future.shape)}")
            print(f"  Static_emb:      {tuple(static_emb.shape)}")
            print(f"  S_future:        {tuple(s_future.shape)}")
            print(f"  Head_out:        {tuple(head_out.shape)}")
            print(f"  Y_hat:           {tuple(y_hat.shape)}")
            self._printed_shapes = True

        if return_intermediates:
            return {
                "h0": h0,
                "h_film": h_film,
                "h_tilde": h_tilde,
                "h_graph": h_graph,
                "h_graph_flat": h_graph_flat,
                "hist_token_input": hist_token_input,
                "hist_tokens": hist_tokens,
                "hist_encoded": hist_encoded,
                "global_context": global_context,
                "local_context": local_context,
                "history_context": history_context,
                "future_exog": future_exog,
                "u_future": u_future,
                "static_emb": static_emb,
                "s_future": s_future,
                "hist_gate_alpha": hist_gate_alpha,
                "y_hat": y_hat,
            }

        return y_hat
