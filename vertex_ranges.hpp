// katric: the neighbour id ranges without the global erange_ array (as on the TriC fork, vertex_ranges.hpp).
//
// TriangleCounting keeps erange_ (the first and last neighbour of every global vertex) on every rank and builds it with
// an MPI_Allreduce over 2 nv entries: O(nv) memory and communication per rank. It only ever looks up the range of a
// neighbour of a local vertex, so VertexRanges holds the ranges of the local vertices and of the ghosts (the remote
// neighbours), the latter fetched from their owners: O(local vertices + ghosts) memory, O(ghosts) communication. The
// values are exactly those of erange_ (also (0, 0) for degree < 2), so the pruning, the messages and the counts do not
// change.
#pragma once
#ifndef VERTEX_RANGES_HPP
#define VERTEX_RANGES_HPP

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <mpi.h>

#include "graph.hpp"

namespace xxtric { // katric

class VertexRanges
{
  public:
    explicit VertexRanges(Graph* g) : g_(g)
    {
      MPI_Comm const comm = g_->get_comm();
      int rank, size;
      MPI_Comm_rank(comm, &rank);
      MPI_Comm_size(comm, &size);
      base_ = g_->get_base(rank);
      bound_ = g_->get_bound(rank);

      // the ghosts, grouped by owner
      std::vector<std::vector<GraphElem>> requests(size);
      std::unordered_set<GraphElem> seen;
      for (GraphElem e = 0; e < g_->get_lne(); e++)
      {
        GraphElem const v = g_->get_edge(e).tail_;
        if (!is_local(v) && seen.insert(v).second)
          requests[g_->get_owner(v)].push_back(v);
      }
      seen.clear();

      std::vector<int> scounts(size), rcounts(size), sdispls(size + 1, 0), rdispls(size + 1, 0);
      for (int p = 0; p < size; p++)
        scounts[p] = static_cast<int>(requests[p].size());
      MPI_Alltoall(scounts.data(), 1, MPI_INT, rcounts.data(), 1, MPI_INT, comm);
      for (int p = 0; p < size; p++)
      {
        sdispls[p + 1] = sdispls[p] + scounts[p];
        rdispls[p + 1] = rdispls[p] + rcounts[p];
      }
      std::vector<GraphElem> sbuf(sdispls[size]), rbuf(rdispls[size]);
      for (int p = 0; p < size; p++)
        std::copy(requests[p].begin(), requests[p].end(), sbuf.begin() + sdispls[p]);
      requests.clear();
      MPI_Alltoallv(sbuf.data(), scounts.data(), sdispls.data(), MPI_GRAPH_TYPE,
          rbuf.data(), rcounts.data(), rdispls.data(), MPI_GRAPH_TYPE, comm);

      // answer with (first, last) neighbour of each requested vertex
      std::vector<GraphElem> answers(2 * rbuf.size());
      for (std::size_t i = 0; i < rbuf.size(); i++)
      {
        std::pair<GraphElem, GraphElem> const r = local_range(rbuf[i] - base_);
        answers[2 * i] = r.first;
        answers[2 * i + 1] = r.second;
      }
      for (int p = 0; p < size; p++)
      {
        scounts[p] *= 2;
        rcounts[p] *= 2;
        sdispls[p] *= 2;
        rdispls[p] *= 2;
      }
      std::vector<GraphElem> ranges(2 * sbuf.size());
      MPI_Alltoallv(answers.data(), rcounts.data(), rdispls.data(), MPI_GRAPH_TYPE,
          ranges.data(), scounts.data(), sdispls.data(), MPI_GRAPH_TYPE, comm);

      ghosts_.reserve(sbuf.size());
      for (std::size_t i = 0; i < sbuf.size(); i++)
        ghosts_.emplace(sbuf[i], std::make_pair(ranges[2 * i], ranges[2 * i + 1]));
    }

    /// erange_[x*2]
    GraphElem min(GraphElem x) const { return range(x).first; }
    /// erange_[x*2+1]
    GraphElem max(GraphElem x) const { return range(x).second; }

  private:
    bool is_local(GraphElem v) const { return v >= base_ && v < bound_; }

    std::pair<GraphElem, GraphElem> local_range(GraphElem lv) const
    {
      GraphElem e0, e1;
      g_->edge_range(lv, e0, e1);
      if ((e1 - e0) < 2) // as erange_: left at 0 for degree < 2
        return {0, 0};
      return {g_->get_edge(e0).tail_, g_->get_edge(e1 - 1).tail_};
    }

    std::pair<GraphElem, GraphElem> range(GraphElem x) const
    {
      if (is_local(x))
        return local_range(x - base_);
      auto const it = ghosts_.find(x);
      return it != ghosts_.end() ? it->second : std::make_pair(GraphElem{0}, GraphElem{0});
    }

    Graph* g_;
    GraphElem base_, bound_;
    std::unordered_map<GraphElem, std::pair<GraphElem, GraphElem>> ghosts_;
};

}  // namespace xxtric (katric)

#endif // VERTEX_RANGES_HPP
